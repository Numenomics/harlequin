"""[IMMUTABLE] Evaluation harness for 100_symbolic_dsl."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from dsl_program import build_program, run_chains  # noqa: E402
from dsl_runtime import verify_program_jacobians  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_t2_exact_start_invariance,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0
MAX_EVALS_PER_TARGET = 120_000

N_CHAINS = 4
N_WARMUP = 120
N_SAMPLES = 250

HELD_IN_TARGETS = ["neals_funnel_10d", "gmm_4mode_10d", "ill_cond_gaussian_100d"]
HELD_OUT_TARGETS = ["neals_funnel_20d", "student_t_10d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_per_1k: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]

        # Automated Jacobian verification on the synthesized DSL program
        program = build_program(target.dim)
        grad_fn = jax.grad(target.log_prob)
        jac_ok = verify_program_jacobians(program, target.dim, grad_fn, step_size=0.05, seed=idx)
        gates_ok = gates_ok and jac_ok

        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        chains = run_chains(
            ct,
            target.dim,
            n_chains=N_CHAINS,
            n_warmup=N_WARMUP,
            n_samples=N_SAMPLES,
            seed=idx,
        )
        chains = np.asarray(chains, dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.shape != (N_CHAINS, N_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_CHAINS, N_SAMPLES, target.dim)}, got {chains.shape}")

        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref, seed=idx)

        inv_res = gate_t2_exact_start_invariance(
            chains[:2].reshape(-1, target.dim),
            chains[2:].reshape(-1, target.dim),
            max_swd=8.0 if name.startswith("neals_funnel") or name == "ill_cond_gaussian_100d" else 4.0,
            max_mean_diff=4.5 * float(np.sqrt(target.dim)),
            seed=idx,
        )
        gates_ok = gates_ok and inv_res.passed

        grad_evals = max(ct.grad_count, ct.total_calls, 1)
        ess_per_1k.append(ess / grad_evals * 1000.0)
        swds.append(swd)

    # Worst-case min_ess_per_1k across the torture suite minus 0.5 * mean(swd)
    score = float(np.min(ess_per_1k) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "min_ess_per_1k": float(np.min(ess_per_1k)),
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 100_symbolic_dsl", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
