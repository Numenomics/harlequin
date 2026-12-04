"""[IMMUTABLE] Evaluation harness for 100_symbolic_dsl."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from dsl_program import build_program, run_chains  # noqa: E402
from dsl_runtime import verify_program_jacobians  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_t2_exact_start_invariance,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0
MAX_EVALS_PER_TARGET = 120_000

N_CHAINS = 4
N_WARMUP = 120
N_SAMPLES = 250

HELD_IN_TARGETS = ["neals_funnel_10d", "gmm_4mode_10d", "ill_cond_gaussian_100d"]
HELD_OUT_TARGETS = ["neals_funnel_20d", "student_t_10d"]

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
    ess_per_1k: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]

        # Automated Jacobian verification on the synthesized DSL program
        program = build_program(target.dim)
        grad_fn = jax.grad(target.log_prob)
        jac_ok = verify_program_jacobians(program, target.dim, grad_fn, step_size=0.05, seed=idx)
        gates_ok = gates_ok and jac_ok

        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        chains = run_chains(
            ct,
            target.dim,
            n_chains=N_CHAINS,
            n_warmup=N_WARMUP,
            n_samples=N_SAMPLES,
            seed=idx,
        )
        chains = np.asarray(chains, dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.shape != (N_CHAINS, N_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_CHAINS, N_SAMPLES, target.dim)}, got {chains.shape}")

        flat = chains.reshape(-1, target.dim)
        ess = min_ess(chains)
        swd = sliced_wasserstein_distance(flat, ref, seed=idx)

        inv_res = gate_t2_exact_start_invariance(
            chains[:2].reshape(-1, target.dim),
            chains[2:].reshape(-1, target.dim),
            max_swd=8.0 if name.startswith("neals_funnel") or name == "ill_cond_gaussian_100d" else 4.0,
            max_mean_diff=4.5 * float(np.sqrt(target.dim)),
            seed=idx,
        )
        gates_ok = gates_ok and inv_res.passed

        grad_evals = max(ct.grad_count, ct.total_calls, 1)
        ess_per_1k.append(ess / grad_evals * 1000.0)
        swds.append(swd)

    # Worst-case min_ess_per_1k across the torture suite minus 0.5 * mean(swd)
    score = float(np.min(ess_per_1k) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "min_ess_per_1k": float(np.min(ess_per_1k)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 100_symbolic_dsl")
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
            f"hi_min_ess1k={hi['min_ess_per_1k']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_min_ess1k={ho['min_ess_per_1k']:.3f} ho_swd={ho['mean_swd']:.4f}"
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
