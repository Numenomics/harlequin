"""Reusable harness template for Output Representation 6: Certified Audit.

Evaluates interval/Taylor enclosures and adversarial convergence auditors
returning certified bounds ``(lo, hi)`` or diagnostic scores. Enforces T1
certified containment (``gate_certified_containment``) and zero false certs.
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
from shared.gates import TimeoutError, gate_certified_containment, run_with_timeout  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0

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


def default_certified_audit_solver(true_vals: np.ndarray, half_width: float = 0.5) -> list[tuple[float, float]]:
    """Minimal certified interval baseline (replace with project enclosure solver)."""
    return [(float(v - half_width), float(v + half_width)) for v in true_vals]


def evaluate_audit(true_vals: np.ndarray) -> dict[str, float | bool]:
    bounds = default_certified_audit_solver(true_vals)
    contained = gate_certified_containment(bounds, true_vals)
    widths = np.array([hi - lo for lo, hi in bounds], dtype=np.float64)
    score = float(-np.mean(widths))
    return {
        "score": score,
        "mean_width": float(np.mean(widths)),
        "gate_pass": contained,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi_truth = np.array([0.0, 1.5, -2.0], dtype=np.float64)
    ho_truth = np.array([0.5, -1.0, 3.0], dtype=np.float64)
    return {
        "held_in": evaluate_audit(hi_truth),
        "held_out": evaluate_audit(ho_truth),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Certified Audit Harness Template")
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
        summary = f"hi_width={hi['mean_width']:.4f} ho_width={ho['mean_width']:.4f}"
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
