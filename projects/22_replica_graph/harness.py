"""[IMMUTABLE] Harness for Project 22: Replica Exchange Graph (T2).

Evaluates parallel tempering / replica exchange topologies on separated
multimodal targets (gmm_4mode_10d, gmm_8mode_20d) for round-trip rate,
mode-weight TVD, and Sliced Wasserstein Distance.
"""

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
from shared import get_cache_dir
from shared.gates import BudgetExceededError, CountedTarget, TimeoutError, check_no_nans, run_with_timeout
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance
from shared.targets import get_target

from replica_graph import run_parallel_tempering

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 120_000

HELD_IN_TARGETS = ["gmm_4mode_10d"]
HELD_OUT_TARGETS = ["gmm_8mode_20d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    rtr_list: list[float] = []
    tvd_list: list[float] = []
    swd_list: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        chains, rtr = run_parallel_tempering(ct, target.dim, seed=idx)
        chains = np.asarray(chains, dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")

        flat = chains.reshape(-1, target.dim)
        tvd = mode_weight_tvd(flat, target.mode_centers, target.true_weights)
        swd = sliced_wasserstein_distance(flat, ref)

        gates_ok = gates_ok and (tvd <= 0.25) and (swd <= 3.0)
        rtr_list.append(float(rtr))
        tvd_list.append(float(tvd))
        swd_list.append(float(swd))

    score = float(np.mean(rtr_list) - 2.0 * np.mean(tvd_list) - 0.2 * np.mean(swd_list))
    return {
        "score": score,
        "mean_rtr": float(np.mean(rtr_list)),
        "mean_tvd": float(np.mean(tvd_list)),
        "mean_swd": float(np.mean(swd_list)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 22_replica_graph", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
