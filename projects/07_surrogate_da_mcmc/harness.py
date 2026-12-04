"""[IMMUTABLE] Benchmark harness for 07_surrogate_da_mcmc (T2, MCMC Stream, Zero-Autodiff)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402
from surrogate_mcmc import run_surrogate_mcmc  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_ORACLE_CALLS = 5_000

HELD_IN_TARGETS = ["rosenbrock_10d", "eight_schools", "german_credit"]
HELD_OUT_TARGETS = ["student_t_10d", "hier_logistic"]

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


class ZeroGradOracle:
    """Strict zero-autodiff wrapper around MeteredTarget."""

    def __init__(self, mt: MeteredTarget) -> None:
        self._mt = mt
        self.dim = mt.dim

    def log_prob(self, theta):
        return self._mt.log_prob(theta)

    def value_and_grad(self, theta):
        raise PermissionError("Autodiff (value_and_grad) is forbidden in 07_surrogate_da_mcmc.")

    def grad_log_prob(self, theta):
        raise PermissionError("Autodiff (grad_log_prob) is forbidden in 07_surrogate_da_mcmc.")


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
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_per_1k: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        mt = MeteredTarget(target, max_evals=MAX_ORACLE_CALLS)
        oracle = ZeroGradOracle(mt)

        chains = np.asarray(run_surrogate_mcmc(oracle, target.dim, seed=idx), dtype=np.float64)
        if mt.grad_count > 0:
            raise ValueError(f"{name}: autodiff violation (grad_count={mt.grad_count} > 0)")
        if mt.total_calls > MAX_ORACLE_CALLS:
            raise BudgetExceededError(f"{name}: {mt.total_calls} > {MAX_ORACLE_CALLS}")

        check_no_nans(chains, name=f"{name}_chains")
        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref)
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=8.0, max_moment_err=8.0)
        calls = max(mt.total_calls, 1)
        ess_per_1k.append(ess / calls * 1000.0)
        swds.append(swd)

    score = float(np.mean(ess_per_1k) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_per_1k": float(np.mean(ess_per_1k)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="07_surrogate_da_mcmc Harness")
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
            f"hi_ess1k={hi['mean_ess_per_1k']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_ess1k={ho['mean_ess_per_1k']:.3f} ho_swd={ho['mean_swd']:.4f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, PermissionError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
