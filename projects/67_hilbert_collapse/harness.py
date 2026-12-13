"""[IMMUTABLE] Harness for Project 67: Hilbert Collapse (T2, Tractable Density).

Evaluates gradient-free QMC / Hilbert-curve tractable-density importance
sampling on 4D-10D targets (allow_grad=False, <= 10,000 evals).
Hard Gate: Exact normalized log_q, zero gradients, <= 10,000 evals, T2 bounded SWD.
Metric: mean(ess/M) - 0.2 * mean(swd).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hilbert_collapse import fit_hilbert_qmc
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_asymptotic_exact, run_with_timeout
from shared.metrics import is_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 10_000

HELD_IN_TARGETS = ["corr_4d", "student_like_6d"]
HELD_OUT_TARGETS = ["aniso_8d", "corr_10d"]

FIELDNAMES = [
    "timestamp",
    "git_commit",
    "status",
    "held_in_score",
    "held_out_score",
    "gate_pass",
    "wall_sec",
    "notes",
]


class GradientFreeTarget:
    """4D-10D target with allow_grad=False and strict <= 10,000 eval budget."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "corr_4d":
            self.dim, cond, seed_t, self._df = 4, 8.0, 6701, None
        elif name == "student_like_6d":
            self.dim, cond, seed_t, self._df = 6, 10.0, 6702, 8.0
        elif name == "aniso_8d":
            self.dim, cond, seed_t, self._df = 8, 12.0, 6703, None
        elif name == "corr_10d":
            self.dim, cond, seed_t, self._df = 10, 15.0, 6704, None
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        eigs = np.geomspace(1.0 / np.sqrt(cond), np.sqrt(cond), self.dim)
        self._cov = q_mat @ np.diag(eigs) @ q_mat.T
        self._prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
        self._chol = np.linalg.cholesky(self._cov)
        self._mean = rng.uniform(-0.5, 0.5, size=self.dim)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        self.grad_count += 1
        raise PermissionError("Gradients are forbidden (allow_grad=False).")

    def value_and_grad(self, x: np.ndarray):
        self.grad_count += 1
        raise PermissionError("Gradients are forbidden (allow_grad=False).")

    def _raw_log_prob_batch(self, arr: np.ndarray) -> np.ndarray:
        diff = arr - self._mean[None, :]
        quad = np.sum((diff @ self._prec) * diff, axis=-1)
        if self._df is not None:
            return -0.5 * (self._df + self.dim) * np.log1p(quad / self._df)
        return -0.5 * quad

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.total_calls + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return self._raw_log_prob_batch(arr)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def sample_reference(self, n_samples: int = 1024, seed: int = 6700) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self._df is not None:
            z = rng.standard_normal(size=(n_samples, self.dim))
            g = rng.chisquare(self._df, size=n_samples)
            scale = np.sqrt(self._df / g)[:, None]
            return self._mean[None, :] + (z @ self._chol.T) * scale
        return rng.multivariate_normal(self._mean, self._cov, size=n_samples)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def log_result(
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str = "",
) -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def _check_log_q_normalized(samples: np.ndarray, log_q: np.ndarray) -> bool:
    """Verify log_q normalization via E_{x~q}[g(x) / q(x)] = int g(x) dx = 1."""
    if samples.ndim != 2 or log_q.shape != (samples.shape[0],) or samples.shape[0] < 64:
        return False
    d = samples.shape[1]
    mu_hat = np.mean(samples, axis=0)
    cov_hat = np.cov(samples, rowvar=False)
    if cov_hat.ndim == 0:
        cov_hat = np.array([[float(cov_hat)]])
    cov_hat = 0.5 * (cov_hat + cov_hat.T) + 1e-4 * np.eye(d)
    # Slightly narrower reference Gaussian keeps g(x)/q(x) well-behaved in tails.
    cov_ref = 0.85 * cov_hat
    try:
        chol = np.linalg.cholesky(cov_ref)
    except np.linalg.LinAlgError:
        return False
    diff = samples - mu_hat[None, :]
    whitened = np.linalg.solve(chol, diff.T).T
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    log_g = -0.5 * np.sum(whitened * whitened, axis=-1) - 0.5 * (d * np.log(2.0 * np.pi) + log_det)
    lw = log_g - log_q
    m = float(np.max(lw))
    est = float(np.exp(m) * np.mean(np.exp(lw - m)))
    return bool(0.75 <= est <= 1.25)


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = GradientFreeTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=6700 + idx)
        samples, log_q = fit_hilbert_qmc(target, seed=670 + idx + seed_offset)

        if target.grad_count > 0:
            raise PermissionError(f"{name}: gradients used ({target.grad_count})")
        if target.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")

        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64).ravel()
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        gates_ok = gates_ok and _check_log_q_normalized(samples, log_q)

        log_p = target._raw_log_prob_batch(samples)
        log_w = log_p - log_q
        ess = is_ess(log_w)

        # Resample via systematic IS to evaluate weighted posterior SWD
        lw = log_w - np.max(log_w)
        w = np.exp(lw)
        w /= np.sum(w)
        rng = np.random.default_rng(670 + idx + seed_offset)
        res_idx = rng.choice(len(samples), size=min(1024, len(samples)), p=w, replace=True)
        post_samples = samples[res_idx]

        swd = sliced_wasserstein_distance(post_samples, ref)
        mean_err = float(np.linalg.norm(np.mean(post_samples, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=5.0, max_moment_err=5.0)
        ess_ratios.append(ess / max(len(samples), 1))
        swds.append(swd)

    score = float(np.mean(ess_ratios) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 67: Hilbert Collapse harness")
    parser.add_argument("--status", default="keep", choices=["baseline", "keep", "discard", "crash"])
    parser.add_argument("--desc", default="")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        def _run() -> tuple[dict, dict]:
            hi = evaluate_split(HELD_IN_TARGETS, seed_offset=0)
            ho = evaluate_split(HELD_OUT_TARGETS, seed_offset=100)
            return hi, ho

        hi, ho = run_with_timeout(_run, args.timeout)
        wall = time.perf_counter() - t0
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        notes = (
            f"{args.desc} | hi_ess={hi['mean_ess']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_ess={ho['mean_ess']:.3f} ho_swd={ho['mean_swd']:.4f}"
        ).strip(" |")
        log_result(args.status if gate_pass else "crash", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in={hi['score']:.6f} held_out={ho['score']:.6f} wall={wall:.2f}s | {notes}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, PermissionError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
