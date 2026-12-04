"""[IMMUTABLE] Evaluation harness for 107_async_straggler_pool."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from async_straggler_pool import run_straggler_fleet  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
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
MAX_EVALS_PER_TARGET = 120_000
N_WORKERS = 32
T_WALL = 600.0

HELD_IN_TARGETS = ["student_t_10d", "gmm_4mode_10d"]
HELD_OUT_TARGETS = ["eight_schools", "rosenbrock_10d"]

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


def _make_straggler_predicate(name: str, ref: np.ndarray) -> Callable[[np.ndarray], bool]:
    """Define a state-dependent straggler region (~20-25% of posterior mass)."""
    if name in ("student_t_10d", "rosenbrock_10d"):
        r0 = float(np.quantile(np.linalg.norm(ref, axis=1), 0.75))
        return lambda th: float(np.linalg.norm(th)) > r0
    if name == "gmm_4mode_10d":
        return lambda th: float(th[0]) > 1.5
    # eight_schools: funnel neck/tail along log_tau (theta[0])
    q75 = float(np.quantile(ref[:, 0], 0.75))
    return lambda th: float(th[0]) > q75


def _make_latency_fn(
    pred: Callable[[np.ndarray], bool],
    seed: int,
) -> Callable[[np.ndarray], float]:
    """20x adversarial state-dependent step latency in the straggler region."""
    rng = np.random.default_rng(seed)

    def latency_fn(theta: np.ndarray) -> float:
        base = float(0.5 + rng.exponential(0.5))
        return 20.0 * base if pred(theta) else base

    return latency_fn


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_per_sim_sec: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        pred = _make_straggler_predicate(name, ref)
        latency_fn = _make_latency_fn(pred, seed=500 + idx)

        samples, weights, sim_wall, ess = run_straggler_fleet(
            ct,
            target.dim,
            latency_fn=latency_fn,
            n_workers=N_WORKERS,
            t_wall=T_WALL,
            seed=idx,
        )

        samples = np.asarray(samples, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(weights, name=f"{name}_weights")
        check_normalized_weights(weights)
        if not (np.isfinite(sim_wall) and sim_wall > 0.0):
            raise ValueError(f"{name}: invalid sim_wall={sim_wall}")
        if not (np.isfinite(ess) and ess > 0.0):
            raise ValueError(f"{name}: invalid ess={ess}")

        rng = np.random.default_rng(200 + idx)
        resamp_idx = rng.choice(len(samples), size=min(len(samples), 2000), replace=True, p=weights)
        resampled = samples[resamp_idx]

        swd = sliced_wasserstein_distance(resampled, ref, seed=idx)
        est_mean = np.average(samples, axis=0, weights=weights)
        mean_err = float(np.linalg.norm(est_mean - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        # Survivorship-bias check: tail/straggler region probability must match reference
        ref_tail_prob = float(np.mean([pred(x) for x in ref[:2000]]))
        est_tail_prob = float(np.sum(weights * np.array([1.0 if pred(x) else 0.0 for x in samples])))
        tail_err = abs(est_tail_prob - ref_tail_prob)

        gates_ok = gates_ok and gate_asymptotic_exact(
            swd, mean_err, max_swd=5.0, max_moment_err=3.0
        )
        gates_ok = gates_ok and (tail_err <= 0.12)

        ess_per_sim_sec.append(float(ess / sim_wall))
        swds.append(swd)

    score = float(np.mean(ess_per_sim_sec) - 2.0 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_per_sim_sec": float(np.mean(ess_per_sim_sec)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 107_async_straggler_pool")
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
            f"hi_ess_t={hi['mean_ess_per_sim_sec']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_ess_t={ho['mean_ess_per_sim_sec']:.3f} ho_swd={ho['mean_swd']:.4f}"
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
