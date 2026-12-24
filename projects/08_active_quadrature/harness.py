"""[IMMUTABLE] Benchmark harness for 08_active_quadrature (T2, Functional)."""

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
from quadrature import estimate_functionals  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_t3_tunable_stability,
    run_with_timeout,
)
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 1_000

HELD_IN_TARGETS = ["rosenbrock_10d", "gmm_4mode_10d"]
HELD_OUT_TARGETS = ["student_t_10d", "gmm_8mode_20d"]


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    losses: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ref_mean = np.mean(ref, axis=0)
        ref_var = np.var(ref, axis=0)
        ref_q95 = np.quantile(ref, 0.95, axis=0)

        mt = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        out = estimate_functionals(mt, target.dim, seed=idx)
        if mt.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {mt.total_calls} > {MAX_EVALS_PER_TARGET}")

        est_mean = np.asarray(out["mean"], dtype=np.float64)
        est_var = np.asarray(out["var"], dtype=np.float64)
        est_q95 = np.asarray(out["q95"], dtype=np.float64)
        est_logz = float(out["log_Z"])

        check_no_nans(est_mean, name=f"{name}_mean")
        check_no_nans(est_var, name=f"{name}_var")
        check_no_nans(est_q95, name=f"{name}_q95")
        if not np.isfinite(est_logz):
            raise ValueError(f"{name}: non-finite log_Z")

        gates_ok = (
            gates_ok
            and gate_t3_tunable_stability(est_mean).passed
            and gate_t3_tunable_stability(est_var).passed
            and gate_t3_tunable_stability(est_q95).passed
        )

        rmse_mean = float(np.sqrt(np.mean((est_mean - ref_mean) ** 2)))
        rmse_var = float(np.sqrt(np.mean((est_var - ref_var) ** 2)))
        rmse_q95 = float(np.sqrt(np.mean((est_q95 - ref_q95) ** 2)))
        err_logz = abs(est_logz - 0.0)  # All 4 analytical targets have true log_Z = 0.0
        losses.append(rmse_mean + rmse_var + rmse_q95 + 0.1 * err_logz)

    score = float(-np.mean(losses))
    return {
        "score": score,
        "mean_loss": float(np.mean(losses)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 08_active_quadrature", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
