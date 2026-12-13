"""[IMMUTABLE] Harness for Project 69: Suwa-Todo Continuous (T2, MCMC Stream).

Evaluates non-reversible / lifted / MTM continuous MCMC kernels on correlated
targets. Enforces continuous global balance (bounded SWD & moments), zero NaNs.
Metric: mean(min_ess_per_1k) - 0.5 * mean(swd) - 0.5 * mean(reject_rate).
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

from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, gate_asymptotic_exact, run_with_timeout
from shared.metrics import min_ess, sliced_wasserstein_distance
from suwa_todo_cont import sample_suwa_todo_cont

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 100_000

HELD_IN_TARGETS = ["corr_gaussian_8d", "aniso_gaussian_10d", "corr_student_8d"]
HELD_OUT_TARGETS = ["corr_gaussian_14d", "aniso_gaussian_16d", "corr_student_12d"]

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


class ContinuousBalanceTarget:
    """Correlated continuous target with exact reference samples."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "corr_gaussian_8d":
            self.dim, cond, seed_t, self._df = 8, 25.0, 6901, None
        elif name == "aniso_gaussian_10d":
            self.dim, cond, seed_t, self._df = 10, 40.0, 6902, None
        elif name == "corr_student_8d":
            self.dim, cond, seed_t, self._df = 8, 25.0, 6905, 8.0
        elif name == "corr_gaussian_14d":
            self.dim, cond, seed_t, self._df = 14, 30.0, 6903, None
        elif name == "aniso_gaussian_16d":
            self.dim, cond, seed_t, self._df = 16, 45.0, 6904, None
        elif name == "corr_student_12d":
            self.dim, cond, seed_t, self._df = 12, 30.0, 6906, 8.0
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

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        diff = arr - self._mean[None, :]
        quad = np.sum((diff @ self._prec) * diff, axis=-1)
        if self._df is not None:
            return -0.5 * (self._df + self.dim) * np.log1p(quad / self._df)
        return -0.5 * quad

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.grad_count += 1
        diff = arr - self._mean
        pdiff = self._prec @ diff
        quad = float(diff @ pdiff)
        if self._df is not None:
            lp = -0.5 * (self._df + self.dim) * float(np.log1p(quad / self._df))
            g = -((self._df + self.dim) / (self._df + quad)) * pdiff
            return lp, g
        lp = -0.5 * quad
        g = -pdiff
        return lp, g

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        _, g = self.value_and_grad(x)
        return g

    def sample_reference(self, n_samples: int = 1024, seed: int = 6900) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self._df is not None:
            z = rng.standard_normal(size=(n_samples, self.dim))
            g = rng.chisquare(self._df, size=n_samples)
            return self._mean[None, :] + (z @ self._chol.T) * np.sqrt(self._df / g)[:, None]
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


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    ess_per_1k: list[float] = []
    swds: list[float] = []
    rejs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = ContinuousBalanceTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=6900 + idx)
        out = sample_suwa_todo_cont(target, seed=690 + idx + seed_offset)
        if target.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.total_calls} > {MAX_EVALS_PER_TARGET}")

        chains = np.asarray(out["chains"], dtype=np.float64)
        reject_rate = float(out["reject_rate"])
        check_no_nans(chains, name=f"{name}_chains")

        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref)
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = (
            gates_ok
            and (0.0 <= reject_rate <= 1.0)
            and gate_asymptotic_exact(swd, mean_err, max_swd=5.0, max_moment_err=5.0)
        )
        calls = max(target.total_calls, 1)
        ess_per_1k.append(ess / calls * 1000.0)
        swds.append(swd)
        rejs.append(reject_rate)

    score = float(np.mean(ess_per_1k) - 0.5 * np.mean(swds) - 0.5 * np.mean(rejs))
    return {
        "score": score,
        "mean_ess1k": float(np.mean(ess_per_1k)),
        "mean_swd": float(np.mean(swds)),
        "mean_rej": float(np.mean(rejs)),
        "gate_pass": bool(gates_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 69: Suwa-Todo Continuous harness")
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
            f"{args.desc} | hi_ess1k={hi['mean_ess1k']:.3f} hi_rej={hi['mean_rej']:.3f} "
            f"ho_ess1k={ho['mean_ess1k']:.3f} ho_rej={ho['mean_rej']:.3f}"
        ).strip(" |")
        log_result(args.status if gate_pass else "crash", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in={hi['score']:.6f} held_out={ho['score']:.6f} wall={wall:.2f}s | {notes}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
