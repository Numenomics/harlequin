"""[IMMUTABLE] Harness for Project 75: Auction MCMC (T2, Weighted Particles).

Evaluates parallel/adaptive-allocation MCMC estimators on multimodal and
heavy-tailed targets.
Hard Gate: Unbiasedness of aggregated estimator (zero allocation bias), finite
normalized weights, zero NaNs, wall <= 10s.
Metric: worst_mode_or_tail_ess_per_1k - 0.5 * swd.
"""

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

from auction_mcmc import run_auction_mcmc
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    run_with_timeout,
)
from shared.metrics import is_ess, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000
N_SEEDS = 3

HELD_IN_TARGETS = ["gmm_4mode_8d", "student_t_8d"]
HELD_OUT_TARGETS = ["gmm_6mode_10d", "student_t_10d"]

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


class AuctionTarget:
    """Fast multimodal / heavy-tailed target with exact reference draws."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "gmm_4mode_8d":
            self.dim = 8
            self.kind = "gmm"
            rng = np.random.default_rng(7501)
            self.centers = rng.uniform(-1.5, 1.5, size=(4, self.dim))
            self.sigma = 0.65
            self.weights = np.array([0.25, 0.25, 0.25, 0.25])
        elif name == "gmm_6mode_10d":
            self.dim = 10
            self.kind = "gmm"
            rng = np.random.default_rng(7502)
            self.centers = rng.uniform(-1.6, 1.6, size=(6, self.dim))
            self.sigma = 0.65
            self.weights = np.full(6, 1.0 / 6.0)
        elif name == "student_t_8d":
            self.dim = 8
            self.kind = "student_t"
            self.df = 4.0
            self.scale = 1.0
        elif name == "student_t_10d":
            self.dim = 10
            self.kind = "student_t"
            self.df = 3.5
            self.scale = 1.0
        else:
            raise ValueError(f"Unknown target: {name}")

        self.ref_samples = self._sample_reference(2000, seed=7599 + self.dim)
        self.true_mean = np.zeros(self.dim, dtype=np.float64)
        if self.kind == "gmm":
            self.true_mean = np.sum(self.weights[:, None] * self.centers, axis=0)

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "gmm":
            idx = rng.choice(len(self.weights), size=n, p=self.weights)
            return self.centers[idx] + rng.normal(0.0, self.sigma, size=(n, self.dim))
        g = rng.normal(0.0, self.scale, size=(n, self.dim))
        chi2 = rng.chisquare(self.df, size=(n, 1))
        return g / np.sqrt(chi2 / self.df)

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        if self.kind == "gmm":
            diff = arr[:, None, :] - self.centers[None, :, :]
            sq = -0.5 * np.sum(diff * diff, axis=-1) / (self.sigma**2)
            log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma**2))
            return logsumexp(sq + log_norm + np.log(self.weights)[None, :], axis=-1)
        r2 = np.sum(arr * arr, axis=-1) / (self.scale**2)
        return -0.5 * (self.df + self.dim) * np.log1p(r2 / self.df)

    def log_prob(self, x: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(x))[0])

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.grad_count += arr.shape[0]
        if self.kind == "gmm":
            diff = arr[:, None, :] - self.centers[None, :, :]
            sq = -0.5 * np.sum(diff * diff, axis=-1) / (self.sigma**2)
            log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma**2))
            log_comp = sq + log_norm + np.log(self.weights)[None, :]
            lp = logsumexp(log_comp, axis=-1)
            resp = np.exp(log_comp - lp[:, None])
            grad = -np.sum(resp[:, :, None] * diff, axis=1) / (self.sigma**2)
            return lp, grad
        r2 = np.sum(arr * arr, axis=-1) / (self.scale**2)
        lp = -0.5 * (self.df + self.dim) * np.log1p(r2 / self.df)
        denom = self.df * (self.scale**2) + np.sum(arr * arr, axis=-1)
        grad = -((self.df + self.dim) / denom)[:, None] * arr
        return lp, grad

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = self.value_and_grad_batch(np.atleast_2d(x))
        return float(lp[0]), grad[0]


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


def _worst_mode_or_tail_ess_per_1k(
    target: AuctionTarget,
    particles: np.ndarray,
    log_w: np.ndarray,
    total_calls: int,
) -> float:
    if target.kind == "gmm":
        dists = np.linalg.norm(particles[:, None, :] - target.centers[None, :, :], axis=-1)
        assign = np.argmin(dists, axis=-1)
        ess_list = []
        for k in range(len(target.centers)):
            mask = assign == k
            if np.sum(mask) < 4:
                ess_list.append(1.0)
            else:
                ess_list.append(is_ess(log_w[mask]))
        worst_ess = float(min(ess_list))
    else:
        norms = np.linalg.norm(particles, axis=-1)
        med = float(np.median(norms))
        tail_mask = norms >= med
        core_mask = ~tail_mask
        ess_tail = is_ess(log_w[tail_mask]) if np.sum(tail_mask) >= 4 else 1.0
        ess_core = is_ess(log_w[core_mask]) if np.sum(core_mask) >= 4 else 1.0
        worst_ess = float(min(ess_tail, ess_core))
    return worst_ess / max(total_calls, 1) * 1000.0


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores: list[float] = []
    worst_ess_list: list[float] = []
    swds: list[float] = []
    bias_norms: list[float] = []
    gates_ok = True

    for t_idx, name in enumerate(target_names):
        mean_ests = []
        target_ess = []
        target_swd = []
        for s_idx in range(N_SEEDS):
            target = AuctionTarget(name)
            particles, log_w, log_z_hat = run_auction_mcmc(target, target.dim, seed=100 * t_idx + s_idx)
            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_w, name=f"{name}_log_w")
            if not np.isfinite(log_z_hat):
                raise ValueError(f"{name}: non-finite log_z_hat")

            weights = np.exp(log_w - logsumexp(log_w))
            check_normalized_weights(weights)

            est_mean = np.average(particles, axis=0, weights=weights)
            mean_ests.append(est_mean)

            rng = np.random.default_rng(7550 + 10 * t_idx + s_idx)
            resamp_idx = rng.choice(len(particles), size=min(len(particles), 1000), replace=True, p=weights)
            swd = sliced_wasserstein_distance(particles[resamp_idx], target.ref_samples, n_projections=64, seed=s_idx)
            ess_1k = _worst_mode_or_tail_ess_per_1k(target, particles, log_w, target.total_calls)

            target_ess.append(ess_1k)
            target_swd.append(swd)

        # Unbiasedness check across seeds (zero allocation bias)
        agg_mean = np.mean(mean_ests, axis=0)
        bias = float(np.linalg.norm(agg_mean - target.true_mean) / np.sqrt(target.dim))
        bias_norms.append(bias)
        gates_ok = gates_ok and (bias < 1.0) and (float(np.mean(target_swd)) < 5.0)

        w_ess = float(np.mean(target_ess))
        m_swd = float(np.mean(target_swd))
        worst_ess_list.append(w_ess)
        swds.append(m_swd)
        scores.append(w_ess - 0.5 * m_swd)

    return {
        "score": float(np.mean(scores)),
        "worst_ess1k": float(np.mean(worst_ess_list)),
        "mean_swd": float(np.mean(swds)),
        "max_bias": float(np.max(bias_norms)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Auction MCMC Harness")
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
            f"hi_ess1k={hi['worst_ess1k']:.2f} hi_swd={hi['mean_swd']:.3f} hi_bias={hi['max_bias']:.3f} "
            f"ho_ess1k={ho['worst_ess1k']:.2f} ho_swd={ho['mean_swd']:.3f} ho_bias={ho['max_bias']:.3f}"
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
