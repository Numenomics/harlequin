"""[IMMUTABLE] Evaluation harness for 93_chaotic_billiard (T2, MCMC Stream).

Evaluates standard randomized HMC vs deterministic chaotic heat-bath /
Sinai-billiard / Arnold cat-map thermostat samplers on continuous targets.
Hard Gate: Exact marginal invariance (bounded SWD & moment check), zero NaNs,
wall <= 15s.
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

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from chaotic_billiard import run_chains  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 150_000

N_CHAINS = 4
N_WARMUP = 150
N_SAMPLES = 250

HELD_IN_TARGETS = ["rosenbrock_10d", "student_t_10d"]
HELD_OUT_TARGETS = ["ill_cond_gaussian_100d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_per_1k: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        chains = run_chains(
            ct,
            target.dim,
            n_chains=N_CHAINS,
            n_warmup=N_WARMUP,
            n_samples=N_SAMPLES,
            seed=9300 + idx,
        )
        chains = np.asarray(chains, dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.shape != (N_CHAINS, N_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_CHAINS, N_SAMPLES, target.dim)}, got {chains.shape}")

        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref, n_projections=64, seed=idx)
        mean_err = float(
            np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim)
        )

        max_swd = 8.0 if name == "ill_cond_gaussian_100d" else 5.0
        gates_ok = gates_ok and gate_tunable_stability(flat)
        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=max_swd, max_moment_err=3.5)
        grad_evals = max(ct.grad_count, ct.total_calls, 1)
        ess_per_1k.append(ess / grad_evals * 1000.0)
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 93_chaotic_billiard", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
