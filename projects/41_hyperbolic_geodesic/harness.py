"""[IMMUTABLE] Evaluation harness for 41_hyperbolic_geodesic."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from hyperbolic_hmc import run_chain  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import CountedTarget, TimeoutError, check_no_nans, run_with_timeout  # noqa: E402
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 30.0

HELD_IN_TARGETS = ["neals_funnel_10d", "eight_schools"]
HELD_OUT_TARGETS = ["neals_funnel_20d", "horseshoe_regression"]

N_CHAINS = 4
N_WARMUP = 400
N_SAMPLES = 800
MAX_EVALS_PER_TARGET = 120_000

MAX_SWD_STD_TOL = 2.5
MAX_MEAN_ERR_SIGMA = 1.0


def _load_reference_samples(target_name: str) -> np.ndarray:
    path = get_cache_dir() / "targets" / f"{target_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference target cache: {path}")
    data = np.load(path, allow_pickle=False)
    return np.asarray(data["samples"], dtype=np.float64)


def _evaluate_target(target_name: str, seed_offset: int) -> dict[str, float]:
    target = get_target(target_name)
    ref_samples = _load_reference_samples(target_name)
    counted = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

    chains = []
    base_key = jax.random.PRNGKey(4100 + seed_offset)
    chain_keys = jax.random.split(base_key, N_CHAINS)
    for c in range(N_CHAINS):
        draws = run_chain(counted, target.dim, chain_keys[c], N_WARMUP, N_SAMPLES)
        draws_np = np.asarray(draws, dtype=np.float64)
        if draws_np.shape != (N_SAMPLES, target.dim):
            raise ValueError(
                f"Expected chain shape {(N_SAMPLES, target.dim)}, got {draws_np.shape} on {target_name}"
            )
        check_no_nans(draws_np, name=f"{target_name}_chain_{c}")
        chains.append(draws_np)

    total_evals = counted.total_calls
    if total_evals <= 0:
        raise ValueError(f"Zero CountedTarget evaluations recorded on {target_name}")

    chains_arr = np.stack(chains, axis=0)
    flat_samples = chains_arr.reshape(-1, target.dim)

    ess = float(min_ess(chains_arr))
    grad_evals = max(1, counted.grad_count + counted.eval_count)
    ess_per_1k = (ess / float(grad_evals)) * 1000.0

    ref_mean = np.mean(ref_samples, axis=0)
    ref_std = np.std(ref_samples, axis=0) + 1e-8
    emp_mean = np.mean(flat_samples, axis=0)
    mean_err_sigma = float(np.mean(np.abs(emp_mean - ref_mean) / ref_std))

    swd_std = sliced_wasserstein_distance(
        (flat_samples - ref_mean) / ref_std,
        (ref_samples - ref_mean) / ref_std,
        n_projections=128,
        seed=42,
    )

    if swd_std > MAX_SWD_STD_TOL:
        raise ValueError(
            f"Standardized SWD {swd_std:.4f} > {MAX_SWD_STD_TOL:.2f} on {target_name}"
        )
    if mean_err_sigma > MAX_MEAN_ERR_SIGMA:
        raise ValueError(
            f"Mean error {mean_err_sigma:.4f} > {MAX_MEAN_ERR_SIGMA:.2f} sigma on {target_name}"
        )

    return {
        "ess_per_1k": ess_per_1k,
        "min_ess": ess,
        "grad_evals": float(grad_evals),
        "swd": swd_std,
        "mean_err_sigma": mean_err_sigma,
    }


def _evaluate_split(target_names: list[str], base_seed: int) -> dict[str, float]:
    per_target = [
        _evaluate_target(name, base_seed + idx * 100) for idx, name in enumerate(target_names)
    ]
    mean_ess_per_1k = float(np.mean([m["ess_per_1k"] for m in per_target]))
    mean_swd = float(np.mean([m["swd"] for m in per_target]))
    score = mean_ess_per_1k - 2.0 * mean_swd
    return {
        "score": score,
        "mean_ess_per_1k": mean_ess_per_1k,
        "mean_ess": float(np.mean([m["min_ess"] for m in per_target])),
        "mean_swd": mean_swd,
    }


def run_experiment() -> dict[str, dict[str, float]]:
    hi = _evaluate_split(HELD_IN_TARGETS, base_seed=100)
    ho = _evaluate_split(HELD_OUT_TARGETS, base_seed=1000)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 41_hyperbolic_geodesic", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
