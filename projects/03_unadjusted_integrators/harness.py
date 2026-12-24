"""[IMMUTABLE] Benchmark harness for 03_unadjusted_integrators (T3, MCMC Stream)."""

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
from integrator import run_integrator  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_t3_tunable_stability,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_GRAD_EVALS = 2_000
PERTURB_SCALES = (0.8, 1.0, 1.2)

HELD_IN_TARGETS = ["rosenbrock_10d", "eight_schools", "german_credit"]
HELD_OUT_TARGETS = ["student_t_10d", "hier_logistic"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]

        for scale in PERTURB_SCALES:
            mt = MeteredTarget(target, max_evals=MAX_GRAD_EVALS)
            chains = np.asarray(
                run_integrator(mt, target.dim, seed=idx, step_size_scale=scale),
                dtype=np.float64,
            )
            if mt.total_calls > MAX_GRAD_EVALS:
                raise BudgetExceededError(f"{name} (scale={scale}): {mt.total_calls} > {MAX_GRAD_EVALS}")
            check_no_nans(chains, name=f"{name}_scale{scale}_chains")
            flat = chains.reshape(-1, target.dim)
            stab = gate_t3_tunable_stability(flat)
            gates_ok = gates_ok and stab.passed

            if scale == 1.0:
                swds.append(sliced_wasserstein_distance(flat, ref))

    score = float(-np.mean(swds))
    return {
        "score": score,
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 03_unadjusted_integrators", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
