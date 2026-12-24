"""[IMMUTABLE] Evaluation harness for 86_curl_liouville_fm."""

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
from curl_liouville_fm import build_flow  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0
MAX_EVALS_PER_TARGET = 50_000
MAX_ODE_STEPS = 4
N_SAMPLES = 512

HELD_IN_TARGETS = ["rosenbrock_10d", "gmm_4mode_10d", "ill_cond_gaussian_100d"]
HELD_OUT_TARGETS = ["student_t_10d", "neals_funnel_20d"]


def _check_log_q_normalization(
    sample_fn,
    log_q_fn,
    dim: int,
    seed: int,
) -> bool:
    """Self-consistency check: E_q[N(mu_hat, sigma_hat^2)(x) / q(x)] ~= 1.0."""
    n_chk = 512
    draws = np.asarray(sample_fn(n_chk, seed + 500), dtype=np.float64)
    log_q = np.asarray(log_q_fn(draws), dtype=np.float64).ravel()
    check_no_nans(draws, name="norm_check_draws")
    check_no_nans(log_q, name="norm_check_log_q")
    mu = np.mean(draws, axis=0)
    sd = np.maximum(np.std(draws, axis=0), 1e-3)
    log_ref = -0.5 * np.sum(((draws - mu[None, :]) / sd[None, :]) ** 2, axis=-1) - np.sum(
        np.log(sd * np.sqrt(2.0 * np.pi))
    )
    log_ratio = log_ref - log_q
    est = float(np.exp(logsumexp(log_ratio) - np.log(n_chk)))
    return bool(np.isfinite(est) and 0.1 <= est <= 10.0)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_fracs: list[float] = []
    khats: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        sample_fn, log_q_fn, n_steps = build_flow(ct, target.dim, seed=idx)
        if int(n_steps) > MAX_ODE_STEPS or int(n_steps) < 1:
            raise ValueError(f"{name}: n_steps={n_steps} violates 1 <= n_steps <= {MAX_ODE_STEPS}")

        gates_ok = gates_ok and _check_log_q_normalization(sample_fn, log_q_fn, target.dim, idx)

        samples = np.asarray(sample_fn(N_SAMPLES, idx), dtype=np.float64)
        log_q = np.asarray(log_q_fn(samples), dtype=np.float64).ravel()
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_SAMPLES, target.dim) or log_q.shape != (N_SAMPLES,):
            raise ValueError(f"{name}: invalid shapes {samples.shape}, {log_q.shape}")

        lp_batch = jax.jit(jax.vmap(ct.log_prob))
        log_p = np.asarray(lp_batch(jnp.asarray(samples)), dtype=np.float64)
        if ct.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: exceeded {MAX_EVALS_PER_TARGET} evals")

        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")
        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        rng = np.random.default_rng(100 + idx)
        resamp_idx = rng.choice(N_SAMPLES, size=N_SAMPLES, replace=True, p=weights)
        resamp = samples[resamp_idx]
        swd = sliced_wasserstein_distance(resamp, ref)
        mean_err = float(
            np.linalg.norm(np.mean(resamp, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim)
        )

        max_swd = 25.0 if name.startswith("neals_funnel") else 8.0
        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=max_swd, max_moment_err=6.0)

        ess_fracs.append(ess / N_SAMPLES)
        khats.append(k_hat)
        swds.append(swd)

    score = float(
        np.mean(ess_fracs)
        - 0.2 * np.mean(swds)
        - 0.1 * np.mean(np.minimum(khats, 2.0))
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 86_curl_liouville_fm", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
