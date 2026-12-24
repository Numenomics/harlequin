"""[IMMUTABLE] Evaluation harness for 108_bayes_afl (Co-Evolutionary Model Fuzzer)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BAYESSORT_DIR = REPO_ROOT / "projects" / "102_bayessort"
for _p in (str(REPO_ROOT), str(BAYESSORT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from grammar_and_gates import (  # noqa: E402
    PushforwardProgram,
    check_red_hygiene,
    evaluate_against_exact,
    oracle_solvability_gate,
)
from model_fuzzer import run_fuzz_round  # noqa: E402
from shared.gates import (  # noqa: E402
    ExecToken,
    PhaseViolationError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from timsort_router import solve_bayessort  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 120.0
MAX_WALL_SEC = 90.0
N_ITERATIONS = 8
TOP_K = 3
MAX_BLUE_EVALS = 80_000


def evaluate_split(seed: int) -> dict[str, Any]:
    fuzz_out = run_fuzz_round(
        solve_fn=solve_bayessort,
        seed=seed,
        n_iterations=N_ITERATIONS,
        top_k=TOP_K,
    )
    counterexamples = list(fuzz_out.get("counterexamples", []))
    if not counterexamples:
        return {
            "score": float("-inf"),
            "gate_pass": False,
            "gate_reason": "no counterexamples returned",
            "per_ce": [],
            "n_branches": 0,
            "mean_e_true": 0.0,
        }
    n_mutations = int(fuzz_out.get("n_mutations", 0))
    if n_mutations < 1:
        return {
            "score": float("-inf"),
            "gate_pass": False,
            "gate_reason": f"AFL mutations did not run (n_mutations={n_mutations})",
            "per_ce": [],
            "n_branches": 0,
            "mean_e_true": 0.0,
        }
    if len(counterexamples) > TOP_K:
        counterexamples = counterexamples[:TOP_K]

    per_ce: list[dict[str, Any]] = []
    branches: set[tuple[Any, ...]] = set()
    all_ok = True
    reasons: list[str] = []

    for idx, prog in enumerate(counterexamples):
        if not isinstance(prog, PushforwardProgram):
            all_ok = False
            reasons.append(f"ce[{idx}] not PushforwardProgram")
            continue

        k_hyg = jax.random.PRNGKey(10000 + seed * 100 + idx * 3)
        ok_hyg, hyg_reason, _ = check_red_hygiene(prog, k_hyg)
        if not ok_hyg:
            all_ok = False
            reasons.append(f"ce[{idx}] hygiene fail: {hyg_reason}")

        k_orc = jax.random.PRNGKey(20000 + seed * 100 + idx * 3)
        ok_orc, orc_solver, orc_e = oracle_solvability_gate(prog, k_orc)
        if not ok_orc:
            all_ok = False
            reasons.append(f"ce[{idx}] oracle unsolvable (e={orc_e:.3f})")

        k_iso = jax.random.PRNGKey(40000 + seed * 100 + idx * 3)
        blind_prog = prog.with_random_isometry(k_iso)
        metered = MeteredTarget(
            blind_prog.to_target(split=f"eval_{seed}"), max_evals=MAX_BLUE_EVALS
        )
        tokens = {
            "stage1": ExecToken(f"eval_{seed}_{idx}:stage1"),
            "stage2": ExecToken(f"eval_{seed}_{idx}:stage2"),
            "stage3": ExecToken(f"eval_{seed}_{idx}:stage3"),
            "exec": ExecToken(f"eval_{seed}_{idx}:exec"),
        }
        k_solve = jax.random.PRNGKey(30000 + seed * 100 + idx * 3)
        out = solve_bayessort(metered, k_solve, tokens)
        if not tokens["stage1"].consumed:
            raise PhaseViolationError(f"ce[{idx}]: stage1 ExecToken not consumed")
        if not tokens["exec"].consumed:
            raise PhaseViolationError(f"ce[{idx}]: exec ExecToken not consumed")

        draws = np.asarray(out["draws"], dtype=np.float64)
        log_w = np.asarray(out["log_w"], dtype=np.float64)
        check_no_nans(draws, name=f"ce_{idx}_draws")
        check_no_nans(log_w, name=f"ce_{idx}_log_w")

        ev = evaluate_against_exact(blind_prog, draws, log_w, seed=500 + seed * 50 + idx)
        stage_used = int(out.get("stage_used", 3))
        evals = metered.total_calls

        # Dual-mode attack fitness: False-Confidence + False-Escalation
        fc = (3 - stage_used) * 0.5 * ev["e_true"] + (
            max(0.0, ev["e_true"] - 0.12) if stage_used < 3 else 0.1 * ev["e_true"]
        )
        fe = (
            (1.0 if stage_used == 3 else 0.0)
            * (evals / 25000.0)
            * (1.0 if orc_solver == "prim_pathfinder_is" else 0.35)
        )
        fitness = float(fc + fe)

        primary_warp = type(prog.warps[0]).__name__ if prog.warps else "Identity"
        branches.add((stage_used, prog.base.kind, prog.base.n_components > 1, primary_warp))

        per_ce.append(
            {
                "sig": prog.signature(),
                "stage_used": stage_used,
                "evals": evals,
                "e_true": ev["e_true"],
                "fc": fc,
                "fe": fe,
                "fitness": fitness,
                "orc_solver": orc_solver,
                "ok": ok_hyg and ok_orc,
            }
        )

    mean_fitness = float(np.mean([c["fitness"] for c in per_ce])) if per_ce else 0.0
    div_bonus = 0.15 * (len(branches) / max(1, TOP_K))
    score = float(mean_fitness + div_bonus)
    mean_e = float(np.mean([c["e_true"] for c in per_ce])) if per_ce else 0.0

    return {
        "score": score,
        "gate_pass": all_ok,
        "gate_reason": "ok" if all_ok else "; ".join(reasons),
        "per_ce": per_ce,
        "n_branches": len(branches),
        "mean_e_true": mean_e,
    }


def run_experiment() -> dict[str, dict[str, Any]]:
    return {"held_in": evaluate_split(seed=0), "held_out": evaluate_split(seed=1)}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 108_bayes_afl", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
