"""[IMMUTABLE] Evaluation harness for 104_incremental_diff."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from incremental_diff import run_session  # noqa: E402
from sessions import HELD_IN_EDITS, HELD_OUT_EDITS, EditSpec, load_or_build_ref_sessions  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS_FILE = HERE / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0
MAX_EVALS_PER_EDIT = 50_000


def evaluate_session(edits: list[EditSpec], refs: dict[str, np.ndarray], seed: int) -> dict[str, float | bool]:
    counted_edits = []
    cts: list[CountedTarget] = []
    for ed in edits:
        ct = CountedTarget(ed.target, max_evals=MAX_EVALS_PER_EDIT)
        cts.append(ct)
        counted_edits.append(
            {
                "dim": ed.dim,
                "prev_dim": ed.prev_dim,
                "counted_target": ct,
            }
        )

    t0 = time.perf_counter()
    outputs = run_session(counted_edits, seed=seed)
    session_wall = time.perf_counter() - t0

    if len(outputs) != len(edits):
        raise ValueError(f"Expected {len(edits)} outputs, got {len(outputs)}")

    swds: list[float] = []
    mean_errs: list[float] = []
    gates_ok = True
    total_evals = 0

    for idx, (ed, ct, out) in enumerate(zip(edits, cts, outputs)):
        draws = np.asarray(out["draws"], dtype=np.float64)
        check_no_nans(draws, name=f"{ed.name}_draws")
        if draws.ndim != 2 or draws.shape[1] != ed.dim or draws.shape[0] < 100:
            raise ValueError(f"{ed.name}: invalid draws shape {draws.shape}")

        log_w = out.get("log_w")
        if log_w is not None:
            lw = np.asarray(log_w, dtype=np.float64).ravel()
            check_no_nans(lw, name=f"{ed.name}_log_w")
            if lw.shape[0] != draws.shape[0]:
                raise ValueError(f"{ed.name}: log_w length mismatch")
            w = np.exp(lw - logsumexp(lw))
            check_normalized_weights(w)
            rng = np.random.default_rng(200 + idx)
            r_idx = rng.choice(len(draws), size=min(len(draws), 1000), replace=True, p=w)
            eval_draws = draws[r_idx]
        else:
            eval_draws = draws

        ref = refs[ed.name]
        swd = sliced_wasserstein_distance(eval_draws, ref)
        mean_err = float(
            np.linalg.norm(np.mean(eval_draws, axis=0) - np.mean(ref, axis=0)) / np.sqrt(ed.dim)
        )
        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=1.0, max_moment_err=0.6)
        swds.append(swd)
        mean_errs.append(mean_err)
        total_evals += ct.total_calls

    cumulative_cost = session_wall + 0.5 * (total_evals / 1000.0)
    return {
        "score": float(-cumulative_cost),
        "wall_sec": float(session_wall),
        "total_evals": float(total_evals),
        "max_swd": float(np.max(swds)),
        "max_merr": float(np.max(mean_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment(refs: dict[str, np.ndarray] | None = None) -> dict[str, dict[str, float | bool]]:
    if refs is None:
        refs = load_or_build_ref_sessions()
    return {
        "held_in": evaluate_session(HELD_IN_EDITS, refs, seed=0),
        "held_out": evaluate_session(HELD_OUT_EDITS, refs, seed=10),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 104_incremental_diff", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
