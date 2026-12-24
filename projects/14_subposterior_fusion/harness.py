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


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 14_subposterior_fusion", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
