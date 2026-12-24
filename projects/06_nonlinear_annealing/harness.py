"""[IMMUTABLE] Benchmark harness for 06_nonlinear_annealing (T2, Weighted Particles)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from bridge import run_annealing  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    check_unbiased_z,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 50_000
N_PARTICLES = 256
N_SEEDS = 3

HELD_IN_TARGETS = ["gmm_4mode_10d", "rosenbrock_10d"]
HELD_OUT_TARGETS = ["student_t_10d", "gmm_8mode_20d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    log_z_stds: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for t_idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]

        log_zs: list[float] = []
        for s in range(N_SEEDS):
            mt = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
            particles, log_w, log_z_hat = run_annealing(
                mt, target.dim, seed=t_idx * 10 + s, n_particles=N_PARTICLES
            )
            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_w, name=f"{name}_log_w")
            if not np.isfinite(log_z_hat):
                raise ValueError(f"{name}: non-finite log_z_hat")

            weights = np.exp(log_w - logsumexp(log_w))
            check_normalized_weights(weights)
            log_zs.append(float(log_z_hat))

            if s == 0:
                ess = is_ess(log_w)
                rng = np.random.default_rng(100 + t_idx)
                resamp_idx = rng.choice(len(particles), size=len(particles), replace=True, p=weights)
                swd = sliced_wasserstein_distance(particles[resamp_idx], ref)
                ess_ratios.append(ess / len(particles))
                swds.append(swd)

        # All analytical targets in this benchmark have true_log_z == 0.0
        unbiased_ok, _ = check_unbiased_z(log_zs, true_log_z=0.0, tol_sigma=5.0)
        gates_ok = gates_ok and unbiased_ok
        log_z_stds.append(float(np.std(log_zs)))

    score = float(np.mean(ess_ratios) - 0.5 * np.mean(log_z_stds) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_std_logz": float(np.mean(log_z_stds)),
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 06_nonlinear_annealing", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
