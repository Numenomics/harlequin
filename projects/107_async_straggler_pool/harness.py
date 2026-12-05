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

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from async_straggler_pool import run_straggler_fleet  # noqa: E402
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
from shared.targets import Target, get_target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 60.0
MAX_WALL_SEC = 25.0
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


class MeteredLatency:
    """Wraps the 20x state-dependent latency oracle to track true simulated time."""

    def __init__(self, pred: Callable[[np.ndarray], bool], n_workers: int, seed: int) -> None:
        self._pred = pred
        self._n_workers = int(n_workers)
        self._rng = np.random.default_rng(seed)
        self.total_latency: float = 0.0
        self.call_count: int = 0

    def __call__(self, theta: np.ndarray) -> float:
        base = float(0.5 + self._rng.exponential(0.5))
        lat = 20.0 * base if self._pred(theta) else base
        self.total_latency += lat
        self.call_count += 1
        return lat

    @property
    def mean_worker_wall(self) -> float:
        return self.total_latency / max(1, self._n_workers)


def _compute_weighted_ess(samples: np.ndarray, weights: np.ndarray, n_blocks: int = N_WORKERS) -> float:
    """Compute an ungameable weighted ESS inside the harness.

    Takes the minimum of:
    1. Unique-state Kish ESS (exact duplicate rows are merged by summing weights,
       so repeating a state on a fine grid cannot inflate ESS).
    2. Weighted batch-means ESS across ``n_blocks`` contiguous blocks, which
       penalizes serial autocorrelation across each worker's trajectory.
    """
    n, d = samples.shape
    if n < 2:
        return 1.0
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)

    # 1. Unique-state Kish ESS (merge exact duplicate rows)
    rounded = np.ascontiguousarray(np.round(samples, decimals=10))
    row_view = rounded.view(np.dtype((np.void, rounded.dtype.itemsize * d))).ravel()
    _, inv = np.unique(row_view, return_inverse=True)
    u_weights = np.bincount(inv, weights=w)
    kish_unique = float(1.0 / max(np.sum(u_weights**2), 1e-15))

    # 2. Weighted batch-means ESS across equal-weight contiguous blocks
    b = min(int(n_blocks), n // 2)
    if b < 4:
        return kish_unique
    cw = np.cumsum(w)
    edges = np.searchsorted(cw, np.linspace(0.0, 1.0, b + 1)[1:-1])
    edges = np.unique(np.clip(edges, 1, n - 1))
    splits = np.split(np.arange(n), edges)
    b = len(splits)
    if b < 4:
        return kish_unique
    overall_mean = np.sum(w[:, None] * samples, axis=0)
    overall_var = np.sum(w[:, None] * (samples - overall_mean[None, :]) ** 2, axis=0)

    block_w = np.zeros(b, dtype=np.float64)
    block_means = np.zeros((b, d), dtype=np.float64)
    for bi, idx in enumerate(splits):
        wb = w[idx]
        sw = float(np.sum(wb))
        block_w[bi] = sw
        if sw > 0.0:
            block_means[bi] = np.sum(wb[:, None] * samples[idx], axis=0) / sw
        else:
            block_means[bi] = overall_mean

    # Ratio-estimator variance of the weighted mean across blocks
    diff_b = block_means - overall_mean[None, :]
    var_mean = (b / max(b - 1, 1)) * np.sum((block_w[:, None] ** 2) * (diff_b**2), axis=0)
    valid = overall_var > 1e-12
    if not np.any(valid):
        return 1.0
    ess_per_dim = overall_var[valid] / np.maximum(var_mean[valid], 1e-12)
    bm_ess = float(np.min(ess_per_dim))
    return float(max(1.0, min(kish_unique, bm_ess)))


def _survivorship_bias_gate() -> tuple[bool, float, float]:
    """Multi-seed survivorship-bias check under 20x state-dependent latency.

    Tests on a 4D standard Gaussian where P(theta[0] > 0.67448975) = 0.25 and
    E[theta[0]] = 0.0.  Under 20x latency in theta[0] > 0.67448975, naive
    truncation or unweighted inspection fails severely; renewal/holding-time
    weighting passes across seeds.
    """
    dim = 4
    thresh = 0.6744897501960817  # Phi^{-1}(0.75)

    def log_prob(theta: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(theta**2) - 0.5 * dim * jnp.log(2.0 * jnp.pi)

    syn_target = Target(name="syn_surv_4d", dim=dim, split="gate", log_prob=log_prob)
    pred = lambda th: float(th[0]) > thresh

    p_hats: list[float] = []
    mu0_hats: list[float] = []
    for s in range(6):
        ct = MeteredTarget(syn_target, max_evals=60_000)
        lat_oracle = MeteredLatency(pred, n_workers=N_WORKERS, seed=900 + s)
        samples, weights, _sim_wall, _ess = run_straggler_fleet(
            ct,
            dim,
            latency_fn=lat_oracle,
            n_workers=N_WORKERS,
            t_wall=200.0,
            seed=100 + s,
        )
        samples = np.asarray(samples, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        check_no_nans(samples, name=f"surv_seed{s}_samples")
        check_no_nans(weights, name=f"surv_seed{s}_weights")
        check_normalized_weights(weights)
        if (
            lat_oracle.call_count < N_WORKERS
            or lat_oracle.mean_worker_wall < 15.0
            or max(lat_oracle.mean_worker_wall, float(_sim_wall)) < 100.0
        ):
            return False, float("inf"), float("inf")
        p_hats.append(float(np.sum(weights * (samples[:, 0] > thresh))))
        mu0_hats.append(float(np.sum(weights * samples[:, 0])))

    p_err = abs(float(np.mean(p_hats)) - 0.25)
    mu_err = abs(float(np.mean(mu0_hats)) - 0.0)
    passed = bool(p_err <= 0.045 and mu_err <= 0.12)
    return passed, p_err, mu_err


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_per_sim_sec: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = get_target(name)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        ct = MeteredTarget(target, max_evals=MAX_EVALS_PER_TARGET)
        pred = _make_straggler_predicate(name, ref)
        lat_oracle = MeteredLatency(pred, n_workers=N_WORKERS, seed=500 + idx)

        samples, weights, reported_sim_wall, _reported_ess = run_straggler_fleet(
            ct,
            target.dim,
            latency_fn=lat_oracle,
            n_workers=N_WORKERS,
            t_wall=T_WALL,
            seed=idx,
        )

        samples = np.asarray(samples, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(weights, name=f"{name}_weights")
        check_normalized_weights(weights)

        if lat_oracle.call_count < N_WORKERS:
            raise ValueError(f"{name}: latency_fn called only {lat_oracle.call_count} times")
        if lat_oracle.mean_worker_wall < 0.08 * T_WALL:
            raise ValueError(
                f"{name}: metered mean worker wall {lat_oracle.mean_worker_wall:.2f} < {0.08 * T_WALL:.2f}"
            )
        if not (np.isfinite(reported_sim_wall) and reported_sim_wall > 0.0):
            raise ValueError(f"{name}: invalid sim_wall={reported_sim_wall}")

        # Never trust self-reported sim_wall or ess; enforce metered lower bound on wall
        # and compute weighted ESS directly in the harness.
        true_sim_wall = max(float(lat_oracle.mean_worker_wall), float(reported_sim_wall))
        if true_sim_wall < 0.5 * T_WALL:
            raise ValueError(f"{name}: true_sim_wall {true_sim_wall:.2f} < {0.5 * T_WALL:.2f}")
        true_ess = _compute_weighted_ess(samples, weights, n_blocks=N_WORKERS)
        if not (np.isfinite(true_ess) and true_ess > 0.0):
            raise ValueError(f"{name}: invalid harness-computed ess={true_ess}")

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

        ess_per_sim_sec.append(float(true_ess / true_sim_wall))
        swds.append(swd)

    score = float(np.mean(ess_per_sim_sec) - 2.0 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_per_sim_sec": float(np.mean(ess_per_sim_sec)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    surv_ok, surv_p_err, surv_mu_err = _survivorship_bias_gate()
    return {
        "held_in": hi,
        "held_out": ho,
        "surv_gate": {
            "passed": surv_ok,
            "p_err": surv_p_err,
            "mu_err": surv_mu_err,
        },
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
        hi, ho, sg = res["held_in"], res["held_out"], res["surv_gate"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and sg["passed"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_ess_t={hi['mean_ess_per_sim_sec']:.3f} hi_swd={hi['mean_swd']:.4f} "
            f"ho_ess_t={ho['mean_ess_per_sim_sec']:.3f} ho_swd={ho['mean_swd']:.4f} "
            f"surv_p={sg['p_err']:.3f} surv_mu={sg['mu_err']:.3f}"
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
