"""Reusable harness template for Output Representation 5: Functional.

Evaluates algorithms producing expectations ``E_p[f]``, moments, marginals,
or operators rather than raw sample clouds. Enforces stability, moment
accuracy, and T2/T3/T4 validity gates.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    TimeoutError,
    check_no_nans,
    gate_projection_generalization,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0

HELD_IN_TARGETS = ["ill_cond_gaussian_100d"]
HELD_OUT_TARGETS = ["student_t_10d"]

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


def default_functional_solver(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Minimal zero-mean unit-variance functional estimator (replace with project solver)."""
    est_mean = np.zeros(dim, dtype=np.float64)
    est_var = np.ones(dim, dtype=np.float64)
    return est_mean, est_var


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    errs: list[float] = []
    gates_ok = True

    for name in target_names:
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ref_mean = np.mean(ref, axis=0)
        ref_var = np.var(ref, axis=0)

        est_mean, est_var = default_functional_solver(target.dim)
        check_no_nans(est_mean, name=f"{name}_mean")
        check_no_nans(est_var, name=f"{name}_var")
        gates_ok = gates_ok and gate_tunable_stability(est_mean) and gate_tunable_stability(est_var)

        mean_err = float(np.sqrt(np.mean((est_mean - ref_mean) ** 2)))
        var_err = float(np.sqrt(np.mean((est_var - ref_var) ** 2)))
        errs.append(mean_err + 0.1 * var_err)

    return {
        "score": float(-np.mean(errs)),
        "mean_err": float(np.mean(errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Functional Estimator Harness Template")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(
            hi["gate_pass"]
            and ho["gate_pass"]
            and gate_projection_generalization(float(hi["score"]), float(ho["score"]))
            and wall <= MAX_WALL_SEC
        )
        summary = f"hi_err={hi['mean_err']:.4f} ho_err={ho['mean_err']:.4f}"
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
