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
    parser = argparse.ArgumentParser(description="Evaluate 50_adversarial_auditors")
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
        gate_pass = wall <= MAX_WALL_SEC
        summary = (
            f"hi_auc={hi['roc_auc']:.4f} hi_ap={hi['avg_precision']:.4f} hi_brier={hi['brier']:.4f} "
            f"ho_auc={ho['roc_auc']:.4f} ho_ap={ho['avg_precision']:.4f} ho_brier={ho['brier']:.4f} "
            f"mean_evals={hi['mean_evals']:.1f}"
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
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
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
