"""[IMMUTABLE] Harness for Project 61: General INLA (T4, Functional).

Evaluates marginal posterior approximations (mean, var, q05, q95) on
hierarchical latent-Gaussian models (eight_schools, hier_logistic).
Hard Gate: Valid finite marginal estimates (var > 0, q05 < mean < q95),
T4 generalization, wall <= 10s.
Metric: -mean(mean_err + var_err + tail_err).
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
from general_inla import fit_general_inla
from shared import get_cache_dir
from shared.gates import (
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_t4_projection_generalization,
    run_with_timeout,
)
from shared.targets import get_target

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 5_000

HELD_IN_TARGETS = ["eight_schools"]
HELD_OUT_TARGETS = ["hier_logistic"]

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
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def evaluate_split(target_names: list[str], seed_offset: int = 0) -> dict[str, float | bool]:
    losses: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        seed = 610 + idx + seed_offset
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ref_mean = np.mean(ref, axis=0)
        ref_var = np.var(ref, axis=0)
        ref_q05 = np.quantile(ref, 0.05, axis=0)
        ref_q95 = np.quantile(ref, 0.95, axis=0)

        mt = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        out = fit_general_inla(mt, seed=seed)
        if mt.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {mt.total_calls} > {MAX_EVALS_PER_TARGET}")

        est_mean = np.asarray(out["mean"], dtype=np.float64).ravel()
        est_var = np.asarray(out["var"], dtype=np.float64).ravel()
        est_q05 = np.asarray(out["q05"], dtype=np.float64).ravel()
        est_q95 = np.asarray(out["q95"], dtype=np.float64).ravel()

        check_no_nans(est_mean, name=f"{name}_mean")
        check_no_nans(est_var, name=f"{name}_var")
        check_no_nans(est_q05, name=f"{name}_q05")
        check_no_nans(est_q95, name=f"{name}_q95")

        if (
            est_mean.shape != (target.dim,)
            or est_var.shape != (target.dim,)
            or est_q05.shape != (target.dim,)
            or est_q95.shape != (target.dim,)
            or np.any(est_var <= 0.0)
            or np.any(est_q05 >= est_q95)
        ):
            gates_ok = False
            losses.append(100.0)
            continue

        scale = np.sqrt(float(target.dim))
        mean_err = float(np.linalg.norm(est_mean - ref_mean) / scale)
        var_err = float(np.linalg.norm(est_var - ref_var) / scale)
        tail_err = float(
            0.5 * (np.linalg.norm(est_q05 - ref_q05) + np.linalg.norm(est_q95 - ref_q95)) / scale
        )
        losses.append(mean_err + var_err + tail_err)

    return {"score": -float(np.mean(losses)), "gate_pass": bool(gates_ok)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 61: General INLA harness")
    parser.add_argument("--status", default="keep", choices=["baseline", "keep", "discard", "crash"])
    parser.add_argument("--desc", default="")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        def _run() -> tuple[dict, dict]:
            hi = evaluate_split(HELD_IN_TARGETS, seed_offset=0)
            ho = evaluate_split(HELD_OUT_TARGETS, seed_offset=100)
            return hi, ho

        hi, ho = run_with_timeout(_run, args.timeout)
        wall = time.perf_counter() - t0
        g_t4 = gate_t4_projection_generalization(hi["score"], ho["score"], min_held_out=-100.0)
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and g_t4.passed and wall <= MAX_WALL_SEC)
        log_result(args.status, hi["score"], ho["score"], gate_pass, wall, args.desc)
        print(
            f"status={args.status} held_in={hi['score']:.6f} held_out={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall_sec={wall:.2f}"
        )
    except (TimeoutError, BudgetExceededError, Exception) as exc:
        wall = time.perf_counter() - t0
        log_result("crash", "nan", "nan", False, wall, f"{type(exc).__name__}: {exc}")
        print(f"status=crash error={exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
