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
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status: str, hi: float | str, ho: float | str, gate_pass: bool, wall: float, notes: str = "") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            w.writeheader()
        w.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": f"{hi:.6f}" if isinstance(hi, float) else hi,
                "held_out_score": f"{ho:.6f}" if isinstance(ho, float) else ho,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall:.2f}",
                "notes": notes,
            }
        )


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
    parser = argparse.ArgumentParser(description="Replica Exchange Graph Harness")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_rtr={hi['mean_rtr']:.4f} hi_tvd={hi['mean_tvd']:.4f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_rtr={ho['mean_rtr']:.4f} ho_tvd={ho['mean_tvd']:.4f} ho_swd={ho['mean_swd']:.4f}"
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
