"""[IMMUTABLE] Harness for Project 88: Energy Reflow (T2, Tractable Density).

Evaluates 1-step energy reflow / rectified pushforward maps with exact
tractable log|det grad T| and normalized log_q.
Hard Gate: Strictly 1-step inference map with exact log|det grad T| +
normalized log_q, zero NaNs, wall <= 10s.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from energy_reflow import fit_and_sample_energy_reflow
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

HELD_IN_TARGETS = ["corr_gaussian_8d", "funnel_6d"]
HELD_OUT_TARGETS = ["corr_gaussian_12d", "student_t_8d"]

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


class ReflowTarget:
    """Correlated Gaussian, Neal's funnel, and Student-t targets."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "corr_gaussian_8d":
            self.dim, self.kind, seed_t = 8, "gaussian", 8801
            eigs = np.geomspace(0.2, 4.0, self.dim)
        elif name == "corr_gaussian_12d":
            self.dim, self.kind, seed_t = 12, "gaussian", 8802
            eigs = np.geomspace(0.15, 5.0, self.dim)
        elif name == "funnel_6d":
            self.dim, self.kind, seed_t = 6, "funnel", 8803
            eigs = np.ones(self.dim)
        elif name == "student_t_8d":
            self.dim, self.kind, seed_t = 8, "student_t", 8804
            eigs = np.geomspace(0.3, 3.0, self.dim)
            self.df = 5.0
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        self.cov = q_mat @ np.diag(eigs) @ q_mat.T
        self.prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
        self.chol = np.linalg.cholesky(self.cov)
        self.mean = rng.uniform(-0.5, 0.5, size=self.dim)
        self.ref_samples = self._sample_reference(2000, seed=seed_t + 50)

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "gaussian":
            return self.mean[None, :] + rng.normal(size=(n, self.dim)) @ self.chol.T
        if self.kind == "funnel":
            v = rng.normal(0.0, 1.5, size=(n, 1))
            x = rng.normal(0.0, 1.0, size=(n, self.dim - 1)) * np.exp(0.5 * v)
            return np.hstack([v, x])
        z = rng.normal(size=(n, self.dim)) @ self.chol.T
        chi2 = rng.chisquare(self.df, size=(n, 1))
        return z / np.sqrt(chi2 / self.df)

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
        if self.kind == "gaussian":
            d = arr - self.mean[None, :]
            return -0.5 * np.sum((d @ self.prec) * d, axis=-1)
        if self.kind == "funnel":
            v = arr[:, 0]
            rest = arr[:, 1:]
            lp_v = -0.5 * (v / 1.5) ** 2
            lp_r = -0.5 * np.sum(rest * rest, axis=-1) * np.exp(-v) - 0.5 * (self.dim - 1) * v
            return lp_v + lp_r
        quad = np.sum((arr @ self.prec) * arr, axis=-1)
        return -0.5 * (self.df + self.dim) * np.log1p(quad / self.df)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        self._check_budget(1)
        self.grad_count += 1
        if self.kind == "gaussian":
            d = arr - self.mean
            g = -(self.prec @ d)
            return float(0.5 * (g @ d)), g
        if self.kind == "funnel":
            v = arr[0]
            rest = arr[1:]
            exp_mv = np.exp(-v)
            r2 = float(np.sum(rest * rest))
            lp = -0.5 * (v / 1.5) ** 2 - 0.5 * r2 * exp_mv - 0.5 * (self.dim - 1) * v
            grad = np.zeros_like(arr)
            grad[0] = -v / (1.5**2) + 0.5 * r2 * exp_mv - 0.5 * (self.dim - 1)
            grad[1:] = -rest * exp_mv
            return float(lp), grad
        px = self.prec @ arr
        quad = float(px @ arr)
        lp = -0.5 * (self.df + self.dim) * np.log1p(quad / self.df)
        grad = -((self.df + self.dim) / (self.df + quad)) * px
        return float(lp), grad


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
        target = ReflowTarget(name)
        samples, log_q = fit_and_sample_energy_reflow(target, target.dim, seed=8800 + idx)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        log_p = target.log_prob_batch(samples)
        log_w = log_p - log_q
        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)
        swd = sliced_wasserstein_distance(samples, target.ref_samples, n_projections=64, seed=idx)
        mean_err = float(np.linalg.norm(np.mean(samples, axis=0) - np.mean(target.ref_samples, axis=0)) / np.sqrt(target.dim))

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
    parser = argparse.ArgumentParser(description="Energy Reflow Harness")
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
