"""Reusable harness template for Output Representation 4: Implicit Generator.

Evaluates amortized or simulation-based generators ``G(key, n)`` without a
tractable ``log_q``. Uses sample-only discrepancies (SWD, Energy Distance,
RBF MMD) and T4/T5 gates (projection generalization and frequentist coverage).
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
    gate_frequentist_coverage,
    gate_projection_generalization,
    run_with_timeout,
)
from shared.metrics import energy_distance, mmd_rbf, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0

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


def default_implicit_generator(dim: int, n_samples: int = 512, seed: int = 0) -> np.ndarray:
    """Minimal implicit generator baseline (replace with project solver)."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 2.0, size=(n_samples, dim))


def evaluate_split(target_names: list[str]) -> dict[str, float]:
    swds: list[float] = []
    eds: list[float] = []
    mmds: list[float] = []

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        samples = default_implicit_generator(target.dim, n_samples=512, seed=idx)
        check_no_nans(samples, name=f"{name}_samples")
        swds.append(sliced_wasserstein_distance(samples, ref))
        eds.append(energy_distance(samples, ref))
        mmds.append(mmd_rbf(samples, ref))

    score = float(-(np.mean(swds) + np.mean(eds) + np.mean(mmds)))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_ed": float(np.mean(eds)),
        "mean_mmd": float(np.mean(mmds)),
    }


def run_experiment() -> dict[str, dict[str, float]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Implicit Generator Harness Template")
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
            gate_projection_generalization(hi["score"], ho["score"])
            and gate_frequentist_coverage([0.90])  # Replace with empirical SBC coverage
            and wall <= MAX_WALL_SEC
        )
        summary = f"hi_swd={hi['mean_swd']:.4f} ho_swd={ho['mean_swd']:.4f}"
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
