"""[IMMUTABLE] Evaluation harness for 14_subposterior_fusion."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fusion import fuse_subposteriors  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    TimeoutError,
    check_no_nans,
    gate_t4_projection_generalization,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
N_OUT = 2000
MAX_WALL_SEC = 10.0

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


def _tail_quantile_error_5_95(fused: np.ndarray, ref_samples: np.ndarray) -> float:
    ref_std = np.std(ref_samples, axis=0) + 1e-8
    q_targets = np.array([0.05, 0.95])
    ref_q = np.quantile(ref_samples, q_targets, axis=0)
    fused_q = np.quantile(fused, q_targets, axis=0)
    return float(np.mean(np.abs(fused_q - ref_q) / ref_std[None, :]))


def _evaluate_split(entries: list[dict], cache_dir: Path) -> dict[str, float]:
    swds: list[float] = []
    tails: list[float] = []

    for entry in entries:
        data = np.load(cache_dir / entry["file"], allow_pickle=False)
        shards = np.asarray(data["shard_samples"], dtype=np.float64)
        full_samples = np.asarray(data["full_samples"], dtype=np.float64)
        dim = shards.shape[2]

        fused = np.asarray(fuse_subposteriors(shards, n_out=N_OUT), dtype=np.float64)

        if fused.shape != (N_OUT, dim):
            raise ValueError(
                f"Expected fused shape {(N_OUT, dim)}, got {fused.shape} on {entry['file']}"
            )
        check_no_nans(fused, name=f"fused({entry['file']})")
        if np.any(np.std(fused, axis=0) < 1e-6):
            raise ValueError(f"Collapsed covariance in fused draws on {entry['file']}")

        swd = sliced_wasserstein_distance(fused, full_samples, n_projections=128, seed=42)
        tail_err = _tail_quantile_error_5_95(fused, full_samples)
        swds.append(swd)
        tails.append(tail_err)

    mean_swd = float(np.mean(swds))
    mean_tail = float(np.mean(tails))
    composite = -(mean_swd + 0.5 * mean_tail)

    return {
        "composite": composite,
        "swd": mean_swd,
        "tail_q05_95": mean_tail,
    }


def run_experiment() -> dict[str, object]:
    cache_dir = get_cache_dir() / "p14_fusion"
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))

    held_in = [e for e in manifest if e["split"] == "held_in"]
    held_out = [e for e in manifest if e["split"] == "held_out"]

    hi_metrics = _evaluate_split(held_in, cache_dir)
    ho_metrics = _evaluate_split(held_out, cache_dir)
    return {"held_in": hi_metrics, "held_out": ho_metrics}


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 14_subposterior_fusion")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi = res["held_in"]  # type: ignore[index]
        ho = res["held_out"]  # type: ignore[index]
        t4_gate = gate_t4_projection_generalization(
            float(hi["composite"]), float(ho["composite"]), min_held_out=-0.50
        )
        gate_pass = bool(wall <= MAX_WALL_SEC and t4_gate.passed)
        summary = (
            f"hi_swd={hi['swd']:.4f} hi_tail={hi['tail_q05_95']:.4f} "
            f"ho_swd={ho['swd']:.4f} ho_tail={ho['tail_q05_95']:.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail",
                float(hi["composite"]),
                float(ho["composite"]),
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL (wall)"
        print(
            f"[{tag}] held_in_score={hi['composite']:.6f} "
            f"held_out_score={ho['composite']:.6f} wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    except Exception as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("error", "nan", "nan", False, wall, repr(exc))
        print(f"[ERROR] {exc!r} ({wall:.2f}s)")
        raise


if __name__ == "__main__":
    main()
