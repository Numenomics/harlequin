"""[IMMUTABLE] Evaluation harness for 77_jet_radial_collapse."""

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
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from jet_radial_collapse import fit_and_sample  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 50_000
N_SAMPLES = 1024

HELD_IN_TARGETS = ["rosenbrock_10d", "neals_funnel_10d", "ill_cond_gaussian_100d"]
HELD_OUT_TARGETS = ["student_t_10d", "neals_funnel_20d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_fracs: list[float] = []
    khats: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        samples, log_q = fit_and_sample(ct, target.dim, n_samples=N_SAMPLES, seed=idx)
        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_SAMPLES, target.dim) or log_q.shape != (N_SAMPLES,):
            raise ValueError(f"{name}: invalid shapes {samples.shape}, {log_q.shape}")

        lp_batch = jax.jit(jax.vmap(target.log_prob))
        log_p = np.asarray(lp_batch(jnp.asarray(samples)), dtype=np.float64)
        ct.eval_count += N_SAMPLES
        if ct.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: exceeded {MAX_EVALS_PER_TARGET} evals")

        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")
        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        if not np.isfinite(k_hat) or not np.isfinite(ess):
            gates_ok = False

        rng = np.random.default_rng(100 + idx)
        resamp_idx = rng.choice(N_SAMPLES, size=N_SAMPLES, replace=True, p=weights)
        resamp = samples[resamp_idx]
        swd = sliced_wasserstein_distance(resamp, ref)

        gates_ok = gates_ok and gate_tunable_stability(resamp)
        ess_fracs.append(ess / N_SAMPLES)
        khats.append(k_hat)
        swds.append(swd)

    score = float(
        np.mean(ess_fracs)
        - 0.1 * np.mean(np.minimum(khats, 2.0))
        - 0.2 * np.mean(swds)
    )
    return {
        "score": score,
        "mean_ess_frac": float(np.mean(ess_fracs)),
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 77_jet_radial_collapse", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
