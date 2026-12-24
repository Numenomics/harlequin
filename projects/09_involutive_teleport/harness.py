"""[IMMUTABLE] Benchmark harness for 09_involutive_teleport (T2, MCMC Stream)."""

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

import shared  # noqa: F401
from involution import involution_map, run_sampler  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["gmm_4mode_10d"]
HELD_OUT_TARGETS = ["gmm_8mode_20d"]


def _check_involution(dim: int) -> bool:
    rng = np.random.default_rng(42)
    for _ in range(8):
        z = rng.normal(size=(2 * dim,))
        ttz = np.asarray(involution_map(involution_map(z)), dtype=np.float64)
        if ttz.shape != z.shape or not np.all(np.isfinite(ttz)):
            return False
        if float(np.linalg.norm(ttz - z)) >= 1e-10:
            return False
    return True


def _mode_switch_rate(chains: np.ndarray, centers: np.ndarray) -> float:
    # chains: (C, N, D), centers: (K, D)
    c, n, d = chains.shape
    flat = chains.reshape(-1, d)
    dists = np.linalg.norm(flat[:, None, :] - centers[None, :, :], axis=-1)
    labels = np.argmin(dists, axis=1).reshape(c, n)
    switches = np.sum(labels[:, 1:] != labels[:, :-1])
    return float(switches / max(c * (n - 1), 1))


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    switch_rates: list[float] = []
    tvds: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        if not _check_involution(target.dim):
            raise ValueError(f"{name}: involution_map failed ||T(T(z)) - z|| < 1e-10")

        mt = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_sampler(mt, target.dim, seed=idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")

        flat = chains.reshape(-1, target.dim)
        swd = sliced_wasserstein_distance(flat, ref)
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        tvd = mode_weight_tvd(flat, target.mode_centers, target.true_weights)
        msr = _mode_switch_rate(chains, target.mode_centers)

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=8.0, max_moment_err=8.0)
        switch_rates.append(msr)
        tvds.append(tvd)
        swds.append(swd)

    score = float(np.mean(switch_rates) - 2.0 * np.mean(tvds) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mode_switch_rate": float(np.mean(switch_rates)),
        "mode_tvd": float(np.mean(tvds)),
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
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 09_involutive_teleport", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
