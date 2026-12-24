"""[IMMUTABLE] Evaluation harness for 80_matrix_sl."""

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
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from matrix_sl import sample_and_weight  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    check_unbiased_z,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target, get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0
MAX_EVALS_PER_TARGET = 120_000

N_PARTICLES = 256

HELD_IN_TARGETS = ["gmm_4mode_10d", "rosenbrock_10d", "eight_schools"]
HELD_OUT_TARGETS = ["gmm_8mode_20d", "student_t_10d"]


def _check_analytical_gaussian_logz() -> tuple[bool, float]:
    """Verify unbiasedness of log_Z on an analytical shifted 8D Gaussian."""
    dim = 8
    shift = jnp.linspace(-1.0, 1.0, dim)
    log_norm = -0.5 * dim * jnp.log(2.0 * jnp.pi)

    def log_prob(theta: jnp.ndarray) -> jnp.ndarray:
        return -0.5 * jnp.sum((theta - shift) ** 2) + log_norm

    gauss_target = Target(name="analytical_gauss_8d", dim=dim, split="held_in", log_prob=log_prob)
    log_zs: list[float] = []
    for r in range(6):
        ct = CountedTarget(gauss_target, max_evals=MAX_EVALS_PER_TARGET)
        particles, log_w, log_z_hat = sample_and_weight(ct, dim, n_particles=128, seed=1000 + r)
        check_no_nans(particles, name="gauss_particles")
        check_no_nans(log_w, name="gauss_log_w")
        if not np.isfinite(log_z_hat):
            return False, float("inf")
        log_zs.append(float(log_z_hat))

    return check_unbiased_z(log_zs, true_log_z=0.0, tol_sigma=3.5)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_fracs: list[float] = []
    swds: list[float] = []
    tvds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        particles, log_w, log_z_hat = sample_and_weight(ct, target.dim, n_particles=N_PARTICLES, seed=idx)
        particles = np.asarray(particles, dtype=np.float64)
        log_w = np.asarray(log_w, dtype=np.float64).ravel()
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_w, name=f"{name}_log_w")
        if particles.shape != (N_PARTICLES, target.dim) or log_w.shape != (N_PARTICLES,):
            raise ValueError(f"{name}: invalid shapes {particles.shape}, {log_w.shape}")
        if not np.isfinite(log_z_hat):
            raise ValueError(f"{name}: non-finite log_z_hat={log_z_hat}")

        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        ess = is_ess(log_w)
        rng = np.random.default_rng(100 + idx)
        resamp_idx = rng.choice(N_PARTICLES, size=min(N_PARTICLES * 2, 1000), replace=True, p=weights)
        resamp = particles[resamp_idx]
        swd = sliced_wasserstein_distance(resamp, ref)
        mean_err = float(
            np.linalg.norm(np.average(particles, axis=0, weights=weights) - np.mean(ref, axis=0))
            / np.sqrt(target.dim)
        )
        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=8.0, max_moment_err=6.0)

        if target.mode_centers is not None and target.true_weights is not None:
            tvd = mode_weight_tvd(resamp, target.mode_centers, target.true_weights)
            tvds.append(tvd)

        ess_fracs.append(ess / N_PARTICLES)
        swds.append(swd)

    mean_tvd = float(np.mean(tvds)) if tvds else 0.0
    score = float(np.mean(ess_fracs) - 0.2 * np.mean(swds) - 0.5 * mean_tvd)
    return {
        "score": score,
        "mean_ess_frac": float(np.mean(ess_fracs)),
        "mean_swd": float(np.mean(swds)),
        "mean_tvd": mean_tvd,
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    z_ok, z_score = _check_analytical_gaussian_logz()
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    hi["gate_pass"] = bool(hi["gate_pass"] and z_ok)
    hi["z_score"] = z_score
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 80_matrix_sl", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
