"""[IMMUTABLE] Benchmark harness for 10_coalescence_mcmc (T0, Unbiased Coupling)."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from coupling import coupled_mala_estimator  # noqa: E402
from shared import get_cache_dir  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    MeteredTarget,
    TimeoutError,
    check_no_nans,
    gate_t0_finite_unbiased,
    run_with_timeout,
)
from shared.targets import Target, get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 20.0
MAX_EVALS_PER_REPLICATE = 20_000
N_REPLICATES = 16
SYNTH_REPLICATES = 20

HELD_IN_TARGETS = ["rosenbrock_10d", "neals_funnel_10d"]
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
                "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
                "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    taus: list[float] = []
    rmses: list[float] = []
    gates_ok = True

    for t_idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ref_mean = np.mean(ref, axis=0)

        rep_means = []
        rep_taus = []
        for r in range(N_REPLICATES):
            mt = MeteredTarget(target, max_evals=MAX_EVALS_PER_REPLICATE)
            est_mean, tau = coupled_mala_estimator(mt, target.dim, seed=t_idx * 100 + r)
            est_mean = np.asarray(est_mean, dtype=np.float64)
            check_no_nans(est_mean, name=f"{name}_rep{r}_mean")
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError(f"{name}: invalid meeting time tau={tau}")
            rep_means.append(est_mean)
            rep_taus.append(float(tau))

        rep_means_arr = np.stack(rep_means, axis=0)  # (R, D)
        avg_est_mean = np.mean(rep_means_arr, axis=0)
        rmse = float(np.sqrt(np.mean((avg_est_mean - ref_mean) ** 2)))

        # T0 unbiasedness gate across ALL coordinates (Bonferroni-safe tol_sigma=4.0)
        for d in range(target.dim):
            t0_gate = gate_t0_finite_unbiased(rep_means_arr[:, d], float(ref_mean[d]), tol_sigma=4.0)
            gates_ok = gates_ok and t0_gate.passed
        taus.append(float(np.mean(rep_taus)))
        rmses.append(rmse)

    score = float(-np.log1p(np.mean(taus)) - 0.5 * np.mean(rmses))
    return {
        "score": score,
        "mean_tau": float(np.mean(taus)),
        "mean_rmse": float(np.mean(rmses)),
        "gate_pass": gates_ok,
    }


def _check_synthetic_gaussian_t0(dim: int = 5, n_reps: int = SYNTH_REPLICATES) -> bool:
    """Randomized 5D rotated Gaussian T0 unbiasedness check across all coordinates."""
    rng = np.random.default_rng(20261205)
    mu = rng.normal(0.0, 2.0, size=dim)
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    scales = np.exp(rng.uniform(-0.8, 0.8, size=dim))
    prec = (q_mat * (1.0 / (scales**2))) @ q_mat.T
    hidden_c = float(rng.uniform(-10.0, 10.0))

    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    prec_j = jnp.asarray(prec, dtype=jnp.float64)

    def _log_prob(x: jnp.ndarray) -> jnp.ndarray:
        diff = x - mu_j
        return -0.5 * jnp.einsum("...i,ij,...j->...", diff, prec_j, diff) + hidden_c

    synth_target = Target(name="synth_gaussian_5d", dim=dim, split="gate", log_prob=_log_prob)
    reps = []
    for r in range(n_reps):
        mt = MeteredTarget(synth_target, max_evals=MAX_EVALS_PER_REPLICATE)
        est, tau = coupled_mala_estimator(mt, dim, seed=9000 + r)
        est = np.asarray(est, dtype=np.float64)
        check_no_nans(est, name=f"synth_rep{r}_mean")
        if not np.isfinite(tau) or tau <= 0:
            return False
        reps.append(est)
    rep_arr = np.stack(reps, axis=0)
    for d in range(dim):
        if not gate_t0_finite_unbiased(rep_arr[:, d], float(mu[d]), tol_sigma=3.8).passed:
            return False
    return True


def run_experiment() -> dict[str, dict[str, float | bool]]:
    synth_ok = _check_synthetic_gaussian_t0()
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    hi["gate_pass"] = bool(hi["gate_pass"] and synth_ok)
    return {
        "held_in": hi,
        "held_out": ho,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="10_coalescence_mcmc Harness")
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
            f"hi_tau={hi['mean_tau']:.1f} hi_rmse={hi['mean_rmse']:.4f} "
            f"ho_tau={ho['mean_tau']:.1f} ho_rmse={ho['mean_rmse']:.4f}"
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
