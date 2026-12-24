"""[IMMUTABLE] Benchmark harness for 07_surrogate_da_mcmc (T2, MCMC Stream, Zero-Autodiff)."""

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
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402
from surrogate_mcmc import run_surrogate_mcmc  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_ORACLE_CALLS = 5_000

HELD_IN_TARGETS = ["rosenbrock_10d", "eight_schools", "german_credit"]
HELD_OUT_TARGETS = ["student_t_10d", "hier_logistic"]


class ZeroGradOracle:
    """Strict zero-autodiff wrapper around MeteredTarget."""

    def __init__(self, mt: MeteredTarget) -> None:
        self._mt = mt
        self.dim = mt.dim

    def log_prob(self, theta):
        return self._mt.log_prob(theta)

    def value_and_grad(self, theta):
        raise PermissionError("Autodiff (value_and_grad) is forbidden in 07_surrogate_da_mcmc.")

    def grad_log_prob(self, theta):
        raise PermissionError("Autodiff (grad_log_prob) is forbidden in 07_surrogate_da_mcmc.")


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_per_1k: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        mt = MeteredTarget(target, max_evals=MAX_ORACLE_CALLS)
        oracle = ZeroGradOracle(mt)

        chains = np.asarray(run_surrogate_mcmc(oracle, target.dim, seed=idx), dtype=np.float64)
        if mt.grad_count > 0:
            raise ValueError(f"{name}: autodiff violation (grad_count={mt.grad_count} > 0)")
        if mt.total_calls > MAX_ORACLE_CALLS:
            raise BudgetExceededError(f"{name}: {mt.total_calls} > {MAX_ORACLE_CALLS}")

        check_no_nans(chains, name=f"{name}_chains")
        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref)
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=8.0, max_moment_err=8.0)
        calls = max(mt.total_calls, 1)
        ess_per_1k.append(ess / calls * 1000.0)
        swds.append(swd)

    score = float(np.mean(ess_per_1k) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_per_1k": float(np.mean(ess_per_1k)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 07_surrogate_da_mcmc", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
