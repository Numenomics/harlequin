"""[IMMUTABLE] Benchmark harness for 04_beating_pathfinder (T2, Tractable Density)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402
from warper import fit_and_sample  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_PER_MODEL = 10.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 50_000
N_SAMPLES = 512

HELD_IN_TARGETS = ["rosenbrock_10d", "neals_funnel_10d", "eight_schools"]
HELD_OUT_TARGETS = ["student_t_10d", "horseshoe_regression"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    khats: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        t_model = time.perf_counter()
        samples, log_q, log_q_fn = fit_and_sample(ct, target.dim, seed=idx, n_samples=N_SAMPLES)
        model_wall = time.perf_counter() - t_model

        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64).ravel()
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        log_q_check = np.asarray(log_q_fn(samples), dtype=np.float64).ravel()
        if log_q.shape != (N_SAMPLES,) or not np.allclose(log_q, log_q_check, atol=1e-6):
            raise ValueError(f"{name}: log_q inconsistent with log_q_fn")
        if model_wall > MAX_WALL_PER_MODEL:
            gates_ok = False

        lp_fn = jax.jit(target.log_prob)
        log_p = np.array([float(lp_fn(jnp.asarray(x))) for x in samples], dtype=np.float64)
        log_w = log_p - log_q

        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        swd = sliced_wasserstein_distance(samples, ref)
        mean_err = float(np.linalg.norm(np.mean(samples, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=20.0, max_moment_err=20.0)
        ess_ratios.append(ess / N_SAMPLES)
        khats.append(k_hat)
        swds.append(swd)

    frac_good_k = float(np.mean(np.asarray(khats) < 0.7))
    score = float(frac_good_k + 0.3 * np.mean(ess_ratios) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "frac_good_k": frac_good_k,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_khat": float(np.mean(khats)),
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 04_beating_pathfinder", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
