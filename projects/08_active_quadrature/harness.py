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
    parser = argparse.ArgumentParser(description="08_active_quadrature Harness")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = f"hi_loss={hi['mean_loss']:.4f} ho_loss={ho['mean_loss']:.4f}"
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
