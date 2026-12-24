"""[IMMUTABLE] Benchmark harness for 10_coalescence_mcmc (T0, Unbiased Coupling)."""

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
from coupling import coupled_mala_estimator  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_t0_finite_unbiased,
    run_with_timeout,
)
from shared.targets import Target, get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_REPLICATE = 20_000
N_REPLICATES = 16
SYNTH_REPLICATES = 20

HELD_IN_TARGETS = ["rosenbrock_10d", "neals_funnel_10d"]
HELD_OUT_TARGETS = ["student_t_10d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    taus: list[float] = []
    rmses: list[float] = []
    gates_ok = True

    for t_idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ref_mean = np.mean(ref, axis=0)

        rep_means = []
        rep_taus = []
        for r in range(N_REPLICATES):
            mt = MeteredTarget(target, max_evals=MAX_EVALS_PER_REPLICATE)
            est_mean, tau = coupled_mala_estimator(mt, target.dim, seed=t_idx * 100 + r)
            est_mean = np.asarray(est_mean, dtype=np.float64)
            check_no_nans(est_mean, name=f"{name}_rep{r}_mean")
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError(f"{name}: invalid meeting time tau={tau}")
            rep_means.append(est_mean)
            rep_taus.append(float(tau))

        rep_means_arr = np.stack(rep_means, axis=0)  # (R, D)
        avg_est_mean = np.mean(rep_means_arr, axis=0)
        rmse = float(np.sqrt(np.mean((avg_est_mean - ref_mean) ** 2)))

        # T0 unbiasedness gate across ALL coordinates (Bonferroni-safe tol_sigma=4.0)
        for d in range(target.dim):
            t0_gate = gate_t0_finite_unbiased(rep_means_arr[:, d], float(ref_mean[d]), tol_sigma=4.0)
            gates_ok = gates_ok and t0_gate.passed
        taus.append(float(np.mean(rep_taus)))
        rmses.append(rmse)

    score = float(-np.log1p(np.mean(taus)) - 0.5 * np.mean(rmses))
    return {
        "score": score,
        "mean_tau": float(np.mean(taus)),
        "mean_rmse": float(np.mean(rmses)),
        "gate_pass": gates_ok,
    }


def _check_synthetic_gaussian_t0(dim: int = 5, n_reps: int = SYNTH_REPLICATES) -> bool:
    """Randomized 5D rotated Gaussian T0 unbiasedness check across all coordinates."""
    rng = np.random.default_rng(20261205)
    mu = rng.normal(0.0, 2.0, size=dim)
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    scales = np.exp(rng.uniform(-0.8, 0.8, size=dim))
    prec = (q_mat * (1.0 / (scales**2))) @ q_mat.T
    hidden_c = float(rng.uniform(-10.0, 10.0))

    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    prec_j = jnp.asarray(prec, dtype=jnp.float64)

    def _log_prob(x: jnp.ndarray) -> jnp.ndarray:
        diff = x - mu_j
        return -0.5 * jnp.einsum("...i,ij,...j->...", diff, prec_j, diff) + hidden_c

    synth_target = Target(name="synth_gaussian_5d", dim=dim, split="gate", log_prob=_log_prob)
    reps = []
    for r in range(n_reps):
        mt = MeteredTarget(synth_target, max_evals=MAX_EVALS_PER_REPLICATE)
        est, tau = coupled_mala_estimator(mt, dim, seed=9000 + r)
        est = np.asarray(est, dtype=np.float64)
        check_no_nans(est, name=f"synth_rep{r}_mean")
        if not np.isfinite(tau) or tau <= 0:
            return False
        reps.append(est)
    rep_arr = np.stack(reps, axis=0)
    for d in range(dim):
        if not gate_t0_finite_unbiased(rep_arr[:, d], float(mu[d]), tol_sigma=3.8).passed:
            return False
    return True


def run_experiment() -> dict[str, dict[str, float | bool]]:
    synth_ok = _check_synthetic_gaussian_t0()
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    hi["gate_pass"] = bool(hi["gate_pass"] and synth_ok)
    return {
        "held_in": hi,
        "held_out": ho,
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 10_coalescence_mcmc", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
