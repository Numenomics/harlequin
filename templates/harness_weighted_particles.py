"""Reusable harness template for Output Representation 2: Weighted Particles.

Evaluates SMC, Nested Sampling, Importance Sampling, and WISH solvers that
produce a particle cloud ``(N, D)``, normalized weights (or ``log_w``), and
a normalizing-constant estimate ``log_Z_hat``. Enforces weight normalization,
Pareto ``k_hat``, IS-ESS, SWD, and T0/T2/T3 gates.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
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
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["gmm_4mode_10d"]
HELD_OUT_TARGETS = ["student_t_10d"]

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


def default_weighted_particle_solver(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
    n_particles: int = 512,
    proposal_scale: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Minimal Gaussian Importance Sampling baseline (replace with project solver)."""
    rng = np.random.default_rng(seed)
    particles = rng.normal(0.0, proposal_scale, size=(n_particles, dim))
    log_q = -0.5 * np.sum((particles / proposal_scale) ** 2, axis=-1) - dim * np.log(
        proposal_scale * np.sqrt(2.0 * np.pi)
    )
    lp_fn = jax.jit(counted_target.target.log_prob)
    log_p = np.array([float(lp_fn(jnp.asarray(x))) for x in particles], dtype=np.float64)
    counted_target.eval_count += n_particles
    log_w = log_p - log_q
    log_z_hat = float(logsumexp(log_w) - np.log(n_particles))
    return particles, log_w, log_z_hat


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    swds: list[float] = []
    khats: list[float] = []
    ess_ratios: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = CountedTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        particles, log_w, log_z_hat = default_weighted_particle_solver(ct, target.dim, seed=idx)
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_w, name=f"{name}_log_w")
        if not np.isfinite(log_z_hat):
            raise ValueError(f"{name}: non-finite log_z_hat")

        weights = np.exp(log_w - logsumexp(log_w))
        check_normalized_weights(weights)

        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        rng = np.random.default_rng(100 + idx)
        resamp_idx = rng.choice(len(particles), size=min(len(particles), 1000), replace=True, p=weights)
        swd = sliced_wasserstein_distance(particles[resamp_idx], ref)
        mean_err = float(np.linalg.norm(np.average(particles, axis=0, weights=weights) - np.mean(ref, axis=0)) / np.sqrt(target.dim))

        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=8.0, max_moment_err=8.0)
        swds.append(swd)
        khats.append(k_hat)
        ess_ratios.append(ess / len(particles))

    score = float(np.mean(ess_ratios) - 0.1 * np.mean(np.minimum(khats, 2.0)) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mean_swd": float(np.mean(swds)),
        "mean_khat": float(np.mean(khats)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Weighted Particles Harness Template")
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
            f"hi_swd={hi['mean_swd']:.4f} hi_k={hi['mean_khat']:.3f} "
            f"ho_swd={ho['mean_swd']:.4f} ho_k={ho['mean_khat']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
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
