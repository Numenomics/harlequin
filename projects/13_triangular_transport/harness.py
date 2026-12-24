"""[IMMUTABLE] Harness for Project 13: Triangular Transport Maps (T2).

Evaluates triangular transport maps via Importance Sampling (IS-ESS, Pareto k_hat,
SWD) and enforces exact lower-triangular monotonicity, analytical Jacobian
consistency, and strict <= 5s wall-clock budget.
"""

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
from shared import get_cache_dir
from shared.gates import (
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance
from shared.targets import get_target

from transport import fit_and_sample

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 20.0
MAX_WALL_SEC = 5.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["rosenbrock_10d", "eight_schools"]
HELD_OUT_TARGETS = ["student_t_10d"]


def _check_triangular_and_jacobian(map_fn, log_det_fn, dim: int, seed: int) -> bool:
    rng = np.random.default_rng(seed + 999)
    eps = 1e-6
    test_points = [
        np.asarray(rng.normal(size=(dim,)), dtype=np.float64),
        np.asarray(rng.normal(size=(dim,)), dtype=np.float64),
        np.asarray(rng.normal(0.0, 15.0, size=(dim,)), dtype=np.float64),
    ]
    for z in test_points:
        J = np.zeros((dim, dim), dtype=np.float64)
        for j in range(dim):
            dz = np.zeros((dim,), dtype=np.float64)
            dz[j] = eps
            fp = np.asarray(map_fn(jnp.asarray(z + dz, dtype=jnp.float64)), dtype=np.float64)
            fm = np.asarray(map_fn(jnp.asarray(z - dz, dtype=jnp.float64)), dtype=np.float64)
            J[:, j] = (fp - fm) / (2.0 * eps)
        if J.shape != (dim, dim) or not np.all(np.isfinite(J)):
            return False
        upper_err = float(np.max(np.abs(np.triu(J, k=1)))) if dim > 1 else 0.0
        if upper_err > 1e-6:
            return False
        if np.min(np.diag(J)) <= 0.0:
            return False
        _, exact_ld = np.linalg.slogdet(J)
        cand_ld = float(log_det_fn(jnp.asarray(z, dtype=jnp.float64)))
        if abs(cand_ld - exact_ld) > 1e-5:
            return False
    return True


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    khats: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        samples, log_q, map_fn, log_det_fn = fit_and_sample(ct, target.dim, seed=idx)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        gates_ok = gates_ok and _check_triangular_and_jacobian(map_fn, log_det_fn, target.dim, idx)

        lp_fn = jax.jit(target.log_prob)
        log_p = np.asarray(jax.vmap(lp_fn)(jnp.asarray(samples, dtype=jnp.float64)), dtype=np.float64)
        log_w = log_p - log_q
        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        swd = sliced_wasserstein_distance(samples, ref)
        mean_err = float(np.linalg.norm(np.mean(samples, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=5.0, max_moment_err=5.0)
        ess_ratios.append(ess / len(samples))
        khats.append(k_hat)
        swds.append(swd)

    score = float(np.mean(ess_ratios) - 0.1 * np.mean(np.minimum(khats, 2.0)) - 0.2 * np.mean(swds))
    return {
        "score": score,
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 13_triangular_transport", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
