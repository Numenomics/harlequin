"""[IMMUTABLE] Evaluation harness for 106_progressive_stream."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from progressive_stream import run_progressive_stream  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
CHECKPOINTS = (250, 1000, 3000, 8000)
MAX_EVALS_PER_TARGET = CHECKPOINTS[-1]

HELD_IN_TARGETS = ["gmm_4mode_10d", "eight_schools"]
HELD_OUT_TARGETS = ["student_t_10d", "german_credit"]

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


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    auc_ets: list[float] = []
    final_swds: list[float] = []
    gates_ok = True
    log_budgets = np.log10(np.asarray(CHECKPOINTS, dtype=np.float64))

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)

        snapshots = run_progressive_stream(
            ct,
            target.dim,
            checkpoints=CHECKPOINTS,
            seed=idx,
        )
        if ct.total_calls > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(
                f"{name}: metered calls {ct.total_calls} > {MAX_EVALS_PER_TARGET}"
            )
        if len(snapshots) != len(CHECKPOINTS):
            raise ValueError(f"{name}: expected {len(CHECKPOINTS)} snapshots, got {len(snapshots)}")

        prev_evals = 0
        swd_curve: list[float] = []
        last_mean_err = float("inf")

        for cp_idx, (cp_budget, snap) in enumerate(zip(CHECKPOINTS, snapshots)):
            evals_used = int(snap["evals_used"])
            if evals_used > cp_budget or evals_used < prev_evals:
                raise ValueError(
                    f"{name} cp={cp_budget}: invalid monotonic evals_used={evals_used} (prev={prev_evals})"
                )
            prev_evals = evals_used

            particles = np.asarray(snap["particles"], dtype=np.float64)
            log_w = np.asarray(snap["log_weights"], dtype=np.float64)
            check_no_nans(particles, name=f"{name}_cp{cp_budget}_particles")
            check_no_nans(log_w, name=f"{name}_cp{cp_budget}_log_w")
            if particles.ndim != 2 or particles.shape[1] != target.dim or len(particles) != len(log_w):
                raise ValueError(f"{name} cp={cp_budget}: invalid particle/weight shapes")

            if not (np.isfinite(snap["ess"]) and snap["ess"] > 0.0):
                raise ValueError(f"{name} cp={cp_budget}: invalid ess {snap['ess']}")

            weights = np.exp(log_w - logsumexp(log_w))
            check_normalized_weights(weights)

            rng = np.random.default_rng(1000 * idx + cp_idx)
            resamp_idx = rng.choice(len(particles), size=min(len(particles), 1000), replace=True, p=weights)
            swd = sliced_wasserstein_distance(particles[resamp_idx], ref, seed=cp_idx)
            swd_curve.append(swd)

            if cp_idx == len(CHECKPOINTS) - 1:
                est_mean = np.average(particles, axis=0, weights=weights)
                last_mean_err = float(np.linalg.norm(est_mean - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        # Normalized trapezoidal area under SWD vs log10(evals)
        auc_et = float(np.trapezoid(swd_curve, log_budgets) / (log_budgets[-1] - log_budgets[0]))
        auc_ets.append(auc_et)
        final_swds.append(swd_curve[-1])

        gates_ok = gates_ok and gate_asymptotic_exact(
            swd_curve[-1], last_mean_err, max_swd=10.0, max_moment_err=10.0
        )

    score = float(-np.mean(auc_ets))
    return {
        "score": score,
        "mean_auc_et": float(np.mean(auc_ets)),
        "mean_final_swd": float(np.mean(final_swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 106_progressive_stream")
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
        summary = (
            f"hi_auc={hi['mean_auc_et']:.4f} hi_swd={hi['mean_final_swd']:.4f} "
            f"ho_auc={ho['mean_auc_et']:.4f} ho_swd={ho['mean_final_swd']:.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail",
                float(hi["score"]),
                float(ho["score"]),
                gate_pass,
                wall,
                notes,
            )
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
