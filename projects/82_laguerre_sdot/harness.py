"""[IMMUTABLE] Harness for Project 82: Laguerre SDOT (T2, Tractable Density).

Evaluates semi-discrete optimal transport / Laguerre-Voronoi tractable density
proposals on non-convex and multimodal 4D-10D targets.
Hard Gate: Exact normalized log_q, zero NaNs, wall <= 10s.
Metric: mean(ess/M) - 0.2 * mean(swd).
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
from scipy.special import gammaln, logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from laguerre_sdot import fit_and_sample_laguerre_sdot
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["gmm_4mode_4d", "ring_6d"]
HELD_OUT_TARGETS = ["gmm_6mode_8d", "ring_10d"]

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


class NonConvexTarget:
    """Fast 4D-10D multimodal and ring targets with exact reference draws."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "gmm_4mode_4d":
            self.dim, self.kind = 4, "gmm"
            rng = np.random.default_rng(8201)
            self.centers = rng.uniform(-1.6, 1.6, size=(4, self.dim))
            self.sigma = 0.6
            self.weights = np.full(4, 0.25)
        elif name == "gmm_6mode_8d":
            self.dim, self.kind = 8, "gmm"
            rng = np.random.default_rng(8202)
            self.centers = rng.uniform(-1.5, 1.5, size=(6, self.dim))
            self.sigma = 0.65
            self.weights = np.full(6, 1.0 / 6.0)
        elif name == "ring_6d":
            self.dim, self.kind = 6, "ring"
            self.radius = 2.0
            self.sigma = 0.3
        elif name == "ring_10d":
            self.dim, self.kind = 10, "ring"
            self.radius = 2.4
            self.sigma = 0.32
        else:
            raise ValueError(f"Unknown target: {name}")

        self.ref_samples = self._sample_reference(2000, seed=8290 + self.dim)
        self.true_log_z = self._compute_true_log_z()

    def _compute_true_log_z(self) -> float:
        if self.kind == "gmm":
            return 0.0
        d = self.dim
        log_surf = float(np.log(2.0) + 0.5 * d * np.log(np.pi) - gammaln(0.5 * d))
        r = np.linspace(1e-6, self.radius + 12.0 * self.sigma, 20_000)
        log_f = (d - 1) * np.log(r) - 0.5 * ((r - self.radius) / self.sigma) ** 2
        m = float(np.max(log_f))
        log_int = m + float(np.log(np.trapezoid(np.exp(log_f - m), r)))
        return log_surf + log_int

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "gmm":
            idx = rng.choice(len(self.weights), size=n, p=self.weights)
            return self.centers[idx] + rng.normal(0.0, self.sigma, size=(n, self.dim))
        u = rng.normal(size=(n, self.dim))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        # Exact radial marginal p(r) proportional to r^(d-1) exp(-0.5 ((r - R)/sigma)^2)
        grid = np.linspace(max(1e-4, self.radius - 10.0 * self.sigma), self.radius + 10.0 * self.sigma, 50_001)
        log_r = (self.dim - 1) * np.log(grid) - 0.5 * ((grid - self.radius) / self.sigma) ** 2
        cdf = np.cumsum(np.exp(log_r - logsumexp(log_r)))
        cdf /= cdf[-1]
        r = grid[np.clip(np.searchsorted(cdf, rng.random(n)), 0, len(grid) - 1)][:, None]
        return r * u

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
        r = np.sqrt(np.sum(arr * arr, axis=-1) + 1e-12)
        return -0.5 * ((r - self.radius) / self.sigma) ** 2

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
        r = np.sqrt(np.sum(arr * arr, axis=-1) + 1e-12)
        lp = -0.5 * ((r - self.radius) / self.sigma) ** 2
        grad = -(((r - self.radius) / (self.sigma**2)) / r)[:, None] * arr
        return lp, grad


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
    ess_ratios: list[float] = []
    khats: list[float] = []
    swds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = NonConvexTarget(name)
        samples, log_q = fit_and_sample_laguerre_sdot(target, target.dim, seed=8200 + idx)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        log_p = target.log_prob_batch(samples)
        log_w = log_p - log_q
        log_z_hat = float(logsumexp(log_w) - np.log(len(samples)))
        log_z_err = abs(log_z_hat - target.true_log_z)
        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        swd = sliced_wasserstein_distance(samples, target.ref_samples, n_projections=64, seed=idx)
        mean_err = float(np.linalg.norm(np.mean(samples, axis=0) - np.mean(target.ref_samples, axis=0)) / np.sqrt(target.dim))

        # Normalization self-consistency gate: catches unnormalized or mismatched log_q.
        gates_ok = gates_ok and np.isfinite(log_z_err) and (log_z_err < 0.75)
        gates_ok = gates_ok and gate_asymptotic_exact(swd, mean_err, max_swd=6.0, max_moment_err=6.0)
        ess_ratios.append(ess / len(samples))
        khats.append(k_hat)
        swds.append(swd)

    score = float(np.mean(ess_ratios) - 0.2 * np.mean(swds))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_khat": float(np.mean(khats)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Laguerre SDOT Harness")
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
            f"hi_ess={hi['mean_ess_ratio']:.3f} hi_k={hi['mean_khat']:.2f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_ess={ho['mean_ess_ratio']:.3f} ho_k={ho['mean_khat']:.2f} ho_swd={ho['mean_swd']:.3f}"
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
