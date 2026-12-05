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
    notes: str,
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
                "held_in_score": f"{held_in_score:.6f}"
                if isinstance(held_in_score, float)
                else held_in_score,
                "held_out_score": f"{held_out_score:.6f}"
                if isinstance(held_out_score, float)
                else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.3f}",
                "notes": notes.replace("\t", " ").replace("\n", " "),
            }
        )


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
    parser = argparse.ArgumentParser(description="Evaluate 108_bayes_afl")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    parser.add_argument("--verbose", action="store_true", help="Print per-counterexample breakdown")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_e={hi['mean_e_true']:.3f} ho_e={ho['mean_e_true']:.3f} "
            f"hi_br={hi['n_branches']} ho_br={ho['n_branches']}"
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
        if args.verbose:
            for split_name, sres in (("held_in", hi), ("held_out", ho)):
                print(f"--- {split_name} (gate={sres['gate_pass']}, reason={sres['gate_reason']}) ---")
                for c in sres["per_ce"]:
                    print(
                        f"  {c['sig']:36s} stg={c['stage_used']} evals={c['evals']:6d} "
                        f"e={c['e_true']:.3f} fc={c['fc']:.3f} fe={c['fe']:.3f} "
                        f"orc={c['orc_solver']} ok={c['ok']}"
                    )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} "
            f"gate_pass={gate_pass} wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (TimeoutError, ValueError, PhaseViolationError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
