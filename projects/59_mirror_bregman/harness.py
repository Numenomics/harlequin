"""[IMMUTABLE] Harness for Project 59: Mirror / Bregman MCMC (T2, MCMC Stream).

Evaluates constrained-domain samplers on positive-orthant (Gamma / log-normal)
and simplex (Dirichlet) posteriors.
Hard Gate: Strict constraint satisfaction (zero boundary violations),
T2 start-invariance / bounded SWD, zero NaNs, <= 30,000 evals.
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
from mirror_sampler import sample_mirror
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
MAX_EVALS_PER_TARGET = 30_000

HELD_IN_TARGETS = ["gamma_orthant_6d", "dirichlet_simplex_5d"]
HELD_OUT_TARGETS = ["lognormal_orthant_8d", "dirichlet_simplex_8d"]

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


class ConstrainedTarget:
    """Positive-orthant or simplex posterior with exact reference samples."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "gamma_orthant_6d":
            self.dim = 6
            self.domain_type = "orthant"
            self._alpha = np.array([2.5, 3.0, 1.8, 4.0, 2.2, 3.5], dtype=np.float64)
            self._beta = np.array([1.2, 1.5, 0.9, 2.0, 1.1, 1.7], dtype=np.float64)
        elif name == "dirichlet_simplex_5d":
            self.dim = 5
            self.domain_type = "simplex"
            self._alpha = np.array([2.0, 3.5, 1.5, 4.0, 2.5], dtype=np.float64)
        elif name == "lognormal_orthant_8d":
            self.dim = 8
            self.domain_type = "orthant"
            self._mu = np.array([0.2, -0.3, 0.4, -0.1, 0.3, -0.2, 0.1, -0.4], dtype=np.float64)
            self._sigma = np.array([0.5, 0.7, 0.4, 0.6, 0.8, 0.5, 0.6, 0.4], dtype=np.float64)
        elif name == "dirichlet_simplex_8d":
            self.dim = 8
            self.domain_type = "simplex"
            self._alpha = np.array([1.8, 2.5, 3.0, 1.4, 2.2, 3.5, 2.0, 1.6], dtype=np.float64)
        else:
            raise ValueError(f"Unknown target: {name}")

    def _charge(self, is_grad: bool = False) -> None:
        if self.eval_count + self.grad_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        if is_grad:
            self.grad_count += 1
        else:
            self.eval_count += 1

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        self._charge(is_grad=True)
        arr = np.asarray(x, dtype=np.float64)
        if np.any(arr <= 0.0):
            return -1e12, np.zeros_like(arr)

        if self.name == "gamma_orthant_6d":
            lp = float(np.sum((self._alpha - 1.0) * np.log(arr) - self._beta * arr))
            grad = (self._alpha - 1.0) / arr - self._beta
            return lp, grad
        if self.name == "lognormal_orthant_8d":
            lx = np.log(arr)
            z = (lx - self._mu) / self._sigma
            lp = float(np.sum(-0.5 * z**2 - lx))
            grad = (-z / self._sigma - 1.0) / arr
            return lp, grad
        # Dirichlet on simplex (log-density on R^D_+)
        lp = float(np.sum((self._alpha - 1.0) * np.log(arr)))
        grad = (self._alpha - 1.0) / arr
        return lp, grad

    def log_prob(self, x: np.ndarray) -> float:
        self._charge(is_grad=False)
        arr = np.asarray(x, dtype=np.float64)
        if np.any(arr <= 0.0):
            return -1e12
        if self.name == "gamma_orthant_6d":
            return float(np.sum((self._alpha - 1.0) * np.log(arr) - self._beta * arr))
        if self.name == "lognormal_orthant_8d":
            lx = np.log(arr)
            z = (lx - self._mu) / self._sigma
            return float(np.sum(-0.5 * z**2 - lx))
        return float(np.sum((self._alpha - 1.0) * np.log(arr)))

    def sample_reference(self, n_samples: int = 1024, seed: int = 5900) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.name == "gamma_orthant_6d":
            return rng.gamma(self._alpha, 1.0 / self._beta, size=(n_samples, self.dim))
        if self.name == "lognormal_orthant_8d":
            return np.exp(self._mu[None, :] + rng.normal(0.0, 1.0, size=(n_samples, self.dim)) * self._sigma[None, :])
        return rng.dirichlet(self._alpha, size=n_samples)


def _check_constraints(chains: np.ndarray, domain_type: str) -> bool:
    if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[1] < 50:
        return False
    if not np.all(np.isfinite(chains)):
        return False
    if np.any(chains <= 0.0):
        return False
    if domain_type == "simplex":
        sums = np.sum(chains, axis=-1)
        if np.max(np.abs(sums - 1.0)) > 1e-6:
            return False
    return True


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
        seed = 590 + idx + seed_offset
        target = ConstrainedTarget(name)
        ref = target.sample_reference(n_samples=1024, seed=9200 + seed)

        chains = np.asarray(sample_mirror(target, seed=seed), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")

        if not _check_constraints(chains, target.domain_type):
            gates_ok = False
            scores.append(-100.0)
            continue

        draws = chains.reshape(-1, target.dim)
        half = draws.shape[0] // 2
        g_inv = gate_t2_exact_start_invariance(draws[:half], draws[half : 2 * half], max_swd=1.0, max_mean_diff=1.0, seed=seed)

        swd = sliced_wasserstein_distance(draws, ref, seed=seed)
        m_err = float(np.linalg.norm(np.mean(draws, axis=0) - np.mean(ref, axis=0)))
        g_asym = gate_asymptotic_exact(swd, m_err, max_swd=1.5, max_moment_err=1.5)
        gates_ok = gates_ok and g_inv.passed and bool(g_asym)

        ess = min_ess(chains)
        n_total = float(chains.shape[0] * chains.shape[1])
        ess_per_1k = 1000.0 * ess / max(n_total, 1.0)
        scores.append(float(ess_per_1k) - 0.5 * float(swd))

    return {"score": float(np.mean(scores)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 59: Mirror / Bregman MCMC harness")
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
