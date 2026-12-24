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

FIELDNAMES = [
    "timestamp",
    "git_commit",
    "status",
    "held_in_score",
    "held_out_score",
    "gate_pass",
    "wall_sec",
    "notes",
]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def log_result(
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str = "",
) -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": (
                    f"{held_in_score:.6f}"
                    if isinstance(held_in_score, float)
                    else held_in_score
                ),
                "held_out_score": (
                    f"{held_out_score:.6f}"
                    if isinstance(held_out_score, float)
                    else held_out_score
                ),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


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
    parser = argparse.ArgumentParser(description="Evaluate 104_incremental_diff")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    refs = load_or_build_ref_sessions()
    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC, refs)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_evals={int(hi['total_evals'])} hi_swd={hi['max_swd']:.3f} "
            f"ho_evals={int(ho['total_evals'])} ho_swd={ho['max_swd']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
