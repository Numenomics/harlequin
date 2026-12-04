"""[IMMUTABLE] Harness for Project 64: Projection Pursuit Bayes (T2, Tractable Density).

Evaluates tractable normalized variational / projection-pursuit density
approximations on skewed and correlated posteriors.
Hard Gate: Valid normalized log_q, <= 2,000 evals, zero NaNs, bounded SWD.
Metric: mean(ess/M) - 0.1 * mean(min(k_hat, 2.0)) - 0.2 * mean(swd).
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

import shared  # noqa: F401
from proj_pursuit_bayes import fit_proj_pursuit
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 2_000
M_IS = 1024

HELD_IN_TARGETS = ["banana_4d", "skewed_corr_4d"]
HELD_OUT_TARGETS = ["banana_6d", "skewed_corr_8d"]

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


class SkewedCorrTarget:
    """Skewed / correlated posterior with analytical sampling and metered evals."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "banana_4d":
            self.dim = 4
            self._b = 0.35
        elif name == "skewed_corr_4d":
            self.dim = 4
            self._rho = 0.65
            self._skew = 0.4
        elif name == "banana_6d":
            self.dim = 6
            self._b = 0.30
        elif name == "skewed_corr_8d":
            self.dim = 8
            self._rho = 0.70
            self._skew = 0.35
        else:
            raise ValueError(f"Unknown target: {name}")

    def _charge(self, n: int, is_grad: bool = False) -> None:
        if self.eval_count + self.grad_count + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        if is_grad:
            self.grad_count += n
        else:
            self.eval_count += n

    def _raw_log_prob_and_grad(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = arr.shape[0]
        if self.name in ("banana_4d", "banana_6d"):
            b = self._b
            x0 = arr[:, 0]
            x1 = arr[:, 1]
            r = x1 - b * (x0**2 - 1.0)
            rest = arr[:, 2:]
            lp = -0.5 * x0**2 - 0.5 * (r / 0.6) ** 2 - 0.5 * np.sum(rest**2, axis=-1)
            grad = np.zeros_like(arr)
            grad[:, 0] = -x0 + (r / 0.36) * (2.0 * b * x0)
            grad[:, 1] = -r / 0.36
            grad[:, 2:] = -rest
            return lp, grad

        # skewed_corr_4d / 8d: x_0 ~ N(0, 1), x_{1:} | x_0 ~ N(rho * x_0 + skew * (x_0^2 - 1), 0.7^2)
        x0 = arr[:, 0]
        rest = arr[:, 1:]
        mean_r = self._rho * x0 + self._skew * (x0**2 - 1.0)
        diff = rest - mean_r[:, None]
        s2 = 0.7**2
        lp = -0.5 * x0**2 - 0.5 * np.sum(diff**2, axis=-1) / s2
        grad = np.zeros_like(arr)
        dmean_dx0 = self._rho + 2.0 * self._skew * x0
        grad[:, 0] = -x0 + np.sum(diff, axis=-1) * dmean_dx0 / s2
        grad[:, 1:] = -diff / s2
        return lp, grad

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._charge(arr.shape[0], is_grad=False)
        lp, _ = self._raw_log_prob_and_grad(arr)
        return lp

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._charge(1, is_grad=True)
        lp, g = self._raw_log_prob_and_grad(arr)
        return float(lp[0]), g[0]

    def sample_reference(self, n_samples: int = 1024, seed: int = 6400) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.name in ("banana_4d", "banana_6d"):
            x0 = rng.normal(0.0, 1.0, size=(n_samples, 1))
            x1 = self._b * (x0**2 - 1.0) + rng.normal(0.0, 0.6, size=(n_samples, 1))
            rest = rng.normal(0.0, 1.0, size=(n_samples, self.dim - 2))
            return np.hstack([x0, x1, rest])
        x0 = rng.normal(0.0, 1.0, size=(n_samples, 1))
        mean_r = self._rho * x0 + self._skew * (x0**2 - 1.0)
        rest = mean_r + rng.normal(0.0, 0.7, size=(n_samples, self.dim - 1))
        return np.hstack([x0, rest])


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


def _check_normalized_log_q(sample_fn, log_q_fn, dim: int, seed: int) -> bool:
    s_test = np.asarray(sample_fn(512, seed + 13), dtype=np.float64)
    if s_test.shape != (512, dim) or not np.all(np.isfinite(s_test)):
        return False
    lq_s = np.asarray(log_q_fn(s_test), dtype=np.float64).ravel()
    if lq_s.shape != (512,) or not np.all(np.isfinite(lq_s)):
        return False

    mu_hat = np.mean(s_test, axis=0)
    sd_hat = np.maximum(np.std(s_test, axis=0) * 1.15, 0.25)
    rng = np.random.default_rng(seed + 777)
    n_chk = 4096
    z = mu_hat[None, :] + rng.normal(0.0, 1.0, size=(n_chk, dim)) * sd_hat[None, :]
    log_g = (
        -0.5 * np.sum(((z - mu_hat[None, :]) / sd_hat[None, :]) ** 2, axis=-1)
        - 0.5 * dim * np.log(2.0 * np.pi)
        - float(np.sum(np.log(sd_hat)))
    )
    lq_z = np.asarray(log_q_fn(z), dtype=np.float64).ravel()
    if lq_z.shape != (n_chk,) or not np.all(np.isfinite(lq_z)):
        return False
    lw = lq_z - log_g
    m = float(np.max(lw))
    est = float(np.exp(m) * np.mean(np.exp(lw - m)))
    return bool(0.65 <= est <= 1.35)


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    scores: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 640 + idx + seed_offset
        target = SkewedCorrTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=9400 + seed)

        fit = fit_proj_pursuit(target, seed=seed)
        if target.eval_count + target.grad_count + M_IS > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: total evals > {MAX_EVALS_PER_TARGET}")

        sample_fn = fit["sample"]
        log_q_fn = fit["log_q"]
        if not _check_normalized_log_q(sample_fn, log_q_fn, target.dim, seed):
            gates_ok = False
            scores.append(-100.0)
            continue

        draws = np.asarray(sample_fn(M_IS, seed + 100), dtype=np.float64)
        check_no_nans(draws, name=f"{name}_draws")

        log_p = target.log_prob_batch(draws)
        log_q = np.asarray(log_q_fn(draws), dtype=np.float64).ravel()
        check_no_nans(log_p, name=f"{name}_log_p")
        check_no_nans(log_q, name=f"{name}_log_q")

        lw = log_p - log_q
        ess = is_ess(lw)
        k_hat = pareto_khat(lw)

        lw_s = lw - np.max(lw)
        w = np.exp(lw_s)
        w /= np.sum(w)
        rng = np.random.default_rng(seed + 200)
        res_draws = draws[rng.choice(M_IS, size=1024, replace=True, p=w)]

        swd = sliced_wasserstein_distance(res_draws, ref, seed=seed)
        m_err = float(np.linalg.norm(np.mean(res_draws, axis=0) - np.mean(ref, axis=0)))
        g_ok = gate_asymptotic_exact(swd, m_err, max_swd=2.5, max_moment_err=2.5)
        gates_ok = gates_ok and bool(g_ok)

        score = float(ess / M_IS) - 0.1 * float(min(k_hat, 2.0)) - 0.2 * float(swd)
        scores.append(score)

    return {"score": float(np.mean(scores)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 64: Projection Pursuit Bayes harness")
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
        log_result(args.status, hi["score"], ho["score"], gate_pass, wall, args.desc)
        print(
            f"status={args.status} held_in={hi['score']:.6f} held_out={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall_sec={wall:.2f}"
        )
    except (TimeoutError, BudgetExceededError, Exception) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, f"{type(exc).__name__}: {exc}")
        print(f"status=crash error={exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
