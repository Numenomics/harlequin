"""Standard experiment harness template with timeout enforcement and results.tsv logging."""

from __future__ import annotations

import csv
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from shared import get_cache_dir  # noqa: F401  # Ensures x64 and worktree cache resolution
from shared.gates import BudgetExceededError, TimeoutError, run_with_timeout

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 120.0

FIELDNAMES = [
    "timestamp",
    "git_commit",
    "status",
    "primary_metric",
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


def log_result(status: str, primary_metric: float | str, wall_sec: float, notes: str = "") -> None:
    """Append a single experiment record to results.tsv."""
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
                "primary_metric": (
                    f"{primary_metric:.6g}" if isinstance(primary_metric, float) else primary_metric
                ),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def run_experiment() -> tuple[float, str]:
    """Implement project-specific evaluation here.

    Returns ``(primary_metric, notes)``.
    """
    raise NotImplementedError("Replace run_experiment() with your project evaluation logic.")


def main() -> None:
    t0 = time.perf_counter()
    try:
        metric, notes = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        log_result("ok", metric, wall, notes)
        print(f"[PASS] metric={metric:.6g} wall={wall:.2f}s | {notes}")
    except (BudgetExceededError, TimeoutError) as exc:
        wall = time.perf_counter() - t0
        log_result("gate_fail", "nan", wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    except Exception as exc:
        wall = time.perf_counter() - t0
        log_result("error", "nan", wall, repr(exc))
        print(f"[ERROR] {exc!r} ({wall:.2f}s)")
        raise


if __name__ == "__main__":
    main()
