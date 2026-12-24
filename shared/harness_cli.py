"""Shared CLI and TSV logging runner for Harlequin project harnesses."""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shared.gates import BudgetExceededError, TimeoutError, run_with_timeout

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


def git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def log_result(
    results_file: Path,
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str = "",
) -> None:
    write_header = not results_file.exists()
    with results_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": git_short_sha(),
                "status": status,
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def _default_summary(hi: dict[str, Any], ho: dict[str, Any]) -> str:
    parts = []
    for prefix, d in (("hi", hi), ("ho", ho)):
        for k, v in d.items():
            if k in ("score", "gate_pass"):
                continue
            if isinstance(v, float):
                parts.append(f"{prefix}_{k}={v:.4g}")
            elif isinstance(v, (int, bool)):
                parts.append(f"{prefix}_{k}={v}")
    return " ".join(parts)


def run_harness_cli(
    run_experiment: Callable[[], dict[str, dict[str, Any]]],
    results_file: Path,
    description: str,
    timeout_sec: float = 90.0,
    max_wall_sec: float = 45.0,
    extra_gate_errors: tuple[type[Exception], ...] = (),
) -> None:
    """Run one experiment, apply the gates, print the verdict and log it.

    `run_experiment` returns `held_in` and `held_out` dicts, each with a `score` and a
    `gate_pass`. A missing key is an error, so a harness cannot pass by omission. Budget,
    timeout and value errors, plus `extra_gate_errors`, count as a failed gate. A harness
    with its own gate or score logic keeps its own `main`.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, timeout_sec)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= max_wall_sec)
        summary = _default_summary(hi, ho)
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(results_file, args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        print(f"[{'PASS' if gate_pass else 'GATE FAIL'}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError, *extra_gate_errors) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result(results_file, "gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
