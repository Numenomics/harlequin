"""[IMMUTABLE] Harness for Project 63: CMA-MCMC (T2, MCMC Stream).

Evaluates gradient-free ensemble MCMC samplers on ill-conditioned 10D-20D
targets. Enforces zero autodiff calls (allow_grad=False), T2 start-invariance
and bounded SWD, zero NaNs, <= 80,000 evals, wall <= 10s.
Metric: mean(min_ess_per_1k) - 0.5 * mean(swd).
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
from cma_mcmc import sample_cma_mcmc
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    gate_t2_exact_start_invariance,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 80_000

HELD_IN_TARGETS = ["ill_cond_10d", "anisotropic_12d"]
HELD_OUT_TARGETS = ["ill_cond_16d", "ill_cond_20d"]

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


class IllCondTarget:
    """Rotated ill-conditioned 10D-20D target with allow_grad=False."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "ill_cond_10d":
            self.dim = 10
            cond = 100.0
            seed_t = 6301
        elif name == "anisotropic_12d":
            self.dim = 12
            cond = 150.0
            seed_t = 6302
        elif name == "ill_cond_16d":
            self.dim = 16
            cond = 200.0
            seed_t = 6303
        elif name == "ill_cond_20d":
            self.dim = 20
            cond = 250.0
            seed_t = 6304
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        eigs = np.geomspace(1.0 / np.sqrt(cond), np.sqrt(cond), self.dim)
        self._cov = q_mat @ np.diag(eigs) @ q_mat.T
        self._prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
        self._mean = rng.uniform(-0.8, 0.8, size=self.dim)

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        raise PermissionError("Autodiff/gradients are forbidden (allow_grad=False).")

    def value_and_grad(self, x: np.ndarray):
        raise PermissionError("Autodiff/gradients are forbidden (allow_grad=False).")

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        diff = arr - self._mean[None, :]
        return -0.5 * np.sum((diff @ self._prec) * diff, axis=-1)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def sample_reference(self, n_samples: int = 1024, seed: int = 6300) -> np.ndarray:
        rng = np.random.default_rng(seed)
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
    scores: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 630 + idx + seed_offset
        target = IllCondTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=9300 + seed)

        chains = np.asarray(sample_cma_mcmc(target, seed=seed), dtype=np.float64)
        if target.grad_count > 0 or target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: grad={target.grad_count}, eval={target.eval_count}")

        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 4 or chains.shape[1] < 50 or chains.shape[2] != target.dim:
            gates_ok = False
            scores.append(-100.0)
            continue

        draws = chains.reshape(-1, target.dim)
        half = draws.shape[0] // 2
        g_inv = gate_t2_exact_start_invariance(draws[:half], draws[half : 2 * half], max_swd=2.0, max_mean_diff=2.5, seed=seed)

        swd = sliced_wasserstein_distance(draws, ref, seed=seed)
        m_err = float(np.linalg.norm(np.mean(draws, axis=0) - np.mean(ref, axis=0)))
        g_asym = gate_asymptotic_exact(swd, m_err, max_swd=2.0, max_moment_err=2.5)
        gates_ok = gates_ok and g_inv.passed and bool(g_asym)

        ess = min_ess(chains)
        n_total = float(chains.shape[0] * chains.shape[1])
        ess_per_1k = 1000.0 * ess / max(n_total, 1.0)
        scores.append(float(ess_per_1k) - 0.5 * float(swd))

    return {"score": float(np.mean(scores)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 63: CMA-MCMC harness")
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
