"""[IMMUTABLE] Evaluation harness for 56_wfr_birth_death."""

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
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402
from wfr_flow import run_particle_flow  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
N_PARTICLES = 64
MAX_STEPS = 500
MAX_EVALS_PER_TARGET = N_PARTICLES * MAX_STEPS + 64

HELD_IN_TARGETS = ["gmm_4mode_10d", "rosenbrock_10d"]
HELD_OUT_TARGETS = ["gmm_8mode_20d", "student_t_10d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    swds: list[float] = []
    aux_errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        particles = run_particle_flow(
            ct,
            target.dim,
            n_particles=N_PARTICLES,
            n_steps=MAX_STEPS,
            seed=idx,
        )
        particles = np.asarray(particles, dtype=np.float64)
        check_no_nans(particles, name=f"{name}_particles")
        if particles.shape != (N_PARTICLES, target.dim):
            raise ValueError(f"{name}: expected ({N_PARTICLES}, {target.dim}), got {particles.shape}")
        gates_ok = gates_ok and gate_tunable_stability(particles)

        swd = sliced_wasserstein_distance(particles, ref)
        if target.mode_centers is not None and target.true_weights is not None:
            dists = np.linalg.norm(
                particles[:, None, :] - target.mode_centers[None, :, :], axis=-1
            )
            nearest = np.argmin(dists, axis=1)
            if len(np.unique(nearest)) < 2:
                gates_ok = False
            aux_err = mode_weight_tvd(particles, target.mode_centers, target.true_weights)
        else:
            p_var = np.var(particles, axis=0)
            r_var = np.var(ref, axis=0)
            aux_err = float(np.mean(np.abs(p_var - r_var) / (r_var + 1e-8)))

        swds.append(swd)
        aux_errs.append(aux_err)

    score = float(-(np.mean(swds) + np.mean(aux_errs)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_aux": float(np.mean(aux_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 56_wfr_birth_death", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
