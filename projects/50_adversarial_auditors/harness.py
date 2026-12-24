"""[IMMUTABLE] Evaluation harness for 50_adversarial_auditors."""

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

from auditor import audit_chain  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_EVALS_PER_CHAIN = 500
MAX_WALL_SEC = 30.0


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U / rank-sum."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_labels = y_true[order]

    # Handle ties with average ranks
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (stepwise precision-recall integral)."""
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    sorted_labels = y_true[order]
    tp = np.cumsum(sorted_labels == 1)
    precisions = tp / np.arange(1, len(sorted_labels) + 1, dtype=np.float64)
    return float(np.sum(precisions[sorted_labels == 1]) / n_pos)


def _evaluate_split(entries: list[dict], cache_dir: Path) -> dict[str, float]:
    y_true_list: list[int] = []
    y_score_list: list[float] = []
    evals_used: list[int] = []

    for entry in entries:
        data = np.load(cache_dir / entry["file"], allow_pickle=False)
        samples = np.asarray(data["samples"], dtype=np.float64)
        label = int(data["label"])
        target_name = str(data["target_name"])

        counted = CountedTarget(get_target(target_name), max_evals=MAX_EVALS_PER_CHAIN)
        score = float(audit_chain(samples, counted))

        check_no_nans(np.array([score]), name=f"p_broken({entry['file']})")
        if not (0.0 <= score <= 1.0):
            raise ValueError(
                f"p_broken for {entry['file']} must be in [0, 1], got {score}"
            )
        if counted.total_calls > MAX_EVALS_PER_CHAIN:
            raise BudgetExceededError(
                f"Used {counted.total_calls} > {MAX_EVALS_PER_CHAIN} on {entry['file']}"
            )

        y_true_list.append(label)
        y_score_list.append(score)
        evals_used.append(counted.total_calls)

    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_score = np.asarray(y_score_list, dtype=np.float64)

    auc = _roc_auc(y_true, y_score)
    ap = _average_precision(y_true, y_score)
    brier = float(np.mean((y_score - y_true) ** 2))
    composite = 0.5 * auc + 0.5 * (1.0 - brier)

    return {
        "composite": composite,
        "roc_auc": auc,
        "avg_precision": ap,
        "brier": brier,
        "mean_evals": float(np.mean(evals_used)),
    }


def run_experiment() -> dict[str, object]:
    cache_dir = get_cache_dir() / "p50_auditor"
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))

    held_in = [e for e in manifest if e["split"] == "held_in"]
    held_out = [e for e in manifest if e["split"] == "held_out"]

    hi_metrics = _evaluate_split(held_in, cache_dir)
    ho_metrics = _evaluate_split(held_out, cache_dir)

    return {"held_in": hi_metrics, "held_out": ho_metrics}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 50_adversarial_auditors", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
