"""[IMMUTABLE] Benchmark harness for 02_highd_svgd (T3, MCMC Stream)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from interaction import compute_kernel, svgd_sample  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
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
MAX_EVALS_PER_TARGET = 50_000
N_PARTICLES = 64

HELD_IN_TARGETS = ["rosenbrock_10d", "neals_funnel_10d", "neals_funnel_50d"]
HELD_OUT_TARGETS = ["neals_funnel_20d", "student_t_10d"]


def _check_psd_kernel(particles: np.ndarray) -> bool:
    k_mat = np.asarray(compute_kernel(jnp.asarray(particles, dtype=jnp.float64)), dtype=np.float64)
    if k_mat.shape != (N_PARTICLES, N_PARTICLES) or not np.all(np.isfinite(k_mat)):
        return False
    if not np.allclose(k_mat, k_mat.T, atol=1e-6):
        return False
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (k_mat + k_mat.T))))
    return min_eig >= -1e-6


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    swds: list[float] = []
    var_errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        particles = np.asarray(svgd_sample(ct, target.dim, seed=idx, n_particles=N_PARTICLES), dtype=np.float64)
        if particles.shape != (N_PARTICLES, target.dim):
            raise ValueError(f"{name}: expected ({N_PARTICLES}, {target.dim}), got {particles.shape}")
        check_no_nans(particles, name=f"{name}_particles")

        psd_ok = _check_psd_kernel(particles)
        stab_ok = gate_t3_tunable_stability(particles).passed
        gates_ok = gates_ok and psd_ok and stab_ok

        swd = sliced_wasserstein_distance(particles, ref)
        var_est = np.var(particles, axis=0)
        var_ref = np.var(ref, axis=0)
        var_cal_err = float(np.mean(np.abs(var_est - var_ref) / (var_ref + 1.0)))

        swds.append(swd)
        var_errs.append(var_cal_err)

    score = float(-(np.mean(swds) + np.mean(var_errs)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_var_err": float(np.mean(var_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 02_highd_svgd", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
