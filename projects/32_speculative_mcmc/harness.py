"""[IMMUTABLE] Harness for Project 32: Speculative MCMC (T2).

Evaluates block-parallel speculative MCMC samplers paired with a cheap
surrogate draft likelihood. Scores effective mixing per parallel batch
(min_ess(chains) / batch_count - 0.5 * swd), enforcing exact distributional
match to the target (SWD <= 0.5, moment error <= 0.5), zero NaNs, and
batch budget.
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

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance

from speculative_mcmc import run_speculative_mcmc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_BATCHES_PER_TARGET = 2_000

HELD_IN_TARGETS = ["correlated_gauss_10d"]
HELD_OUT_TARGETS = ["skew_student_10d"]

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


class SpeculativeTarget:
    """Target with exact batch evaluator and cheap surrogate draft likelihood."""

    def __init__(self, name: str, max_batches: int = MAX_BATCHES_PER_TARGET) -> None:
        self.name = name
        self.dim = 10
        self.max_batches = max_batches
        self.batch_count = 0
        self.eval_count = 0
        self.draft_count = 0

        rng = np.random.default_rng(3200 + (0 if name == "correlated_gauss_10d" else 1))
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        eigs = np.geomspace(0.4, 3.5, self.dim)
        self.cov = q_mat @ np.diag(eigs) @ q_mat.T
        self.prec = np.linalg.inv(self.cov)
        # Cheap diagonal surrogate precision for draft proposals
        self.draft_prec = np.diag(np.diag(self.prec))

    def draft_log_prob_and_grad(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cheap diagonal surrogate (free wrt batch_count)."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self.draft_count += arr.shape[0]
        grad = -(arr @ self.draft_prec)
        lp = -0.5 * np.sum((arr @ self.draft_prec) * arr, axis=-1)
        return (float(lp[0]), grad[0]) if np.ndim(x) == 1 else (lp, grad)

    def _exact_batch(self, x_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.name == "correlated_gauss_10d":
            grad = -(x_mat @ self.prec)
            lp = -0.5 * np.sum((x_mat @ self.prec) * x_mat, axis=-1)
            return lp, grad
        # Mildly nonlinear Student-t / warped target
        quad = np.sum((x_mat @ self.prec) * x_mat, axis=-1)
        df = 8.0
        lp = -0.5 * (df + self.dim) * np.log1p(quad / df)
        grad = -((df + self.dim) / (df + quad))[:, None] * (x_mat @ self.prec)
        return lp, grad

    def log_prob_and_grad_batch(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate K target points in a single parallel batch."""
        arr = np.atleast_2d(np.asarray(x_batch, dtype=np.float64))
        if self.batch_count + 1 > self.max_batches:
            raise BudgetExceededError(f"Batch budget exceeded: > {self.max_batches}")
        self.batch_count += 1
        self.eval_count += arr.shape[0]
        return self._exact_batch(arr)

    def sample_reference(self, n_samples: int = 1024, seed: int = 9932) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.name == "correlated_gauss_10d":
            return rng.multivariate_normal(np.zeros(self.dim), self.cov, size=n_samples)
        # Multivariate Student-t(df=8, shape=self.cov)
        df = 8.0
        g = rng.chisquare(df, size=n_samples) / df
        z = rng.multivariate_normal(np.zeros(self.dim), self.cov, size=n_samples)
        return z / np.sqrt(g)[:, None]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def log_result(status: str, held_in_score: float | str, held_out_score: float | str, gate_pass: bool, wall_sec: float, notes: str = "") -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_short_sha(),
            "status": status,
            "held_in_score": f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score,
            "held_out_score": f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score,
            "gate_pass": str(gate_pass),
            "wall_sec": f"{wall_sec:.2f}",
            "notes": notes,
        })


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, ess_rates, swds = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = SpeculativeTarget(name, MAX_BATCHES_PER_TARGET)
        chains, _ = run_speculative_mcmc(target, target.dim, seed=320 + idx)
        chains = np.asarray(chains, dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C>=2, N, {target.dim}), got {chains.shape}")
        if target.batch_count > MAX_BATCHES_PER_TARGET or target.batch_count == 0:
            raise BudgetExceededError(f"Invalid batch_count={target.batch_count}")

        flat = chains.reshape(-1, target.dim)
        ref = target.sample_reference(1024, seed=9932 + idx)
        swd = sliced_wasserstein_distance(flat, ref, seed=32 + idx)
        mean_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        std_err = float(np.linalg.norm(np.std(flat, axis=0) - np.std(ref, axis=0)) / np.sqrt(target.dim))
        mom_err = max(mean_err, std_err)

        ok = gate_asymptotic_exact(swd, mom_err, max_swd=0.5, max_moment_err=0.5)
        all_ok = all_ok and ok

        ess = float(min_ess(chains))
        ess_per_batch = ess / float(target.batch_count)
        scores.append(ess_per_batch - 0.5 * swd)
        ess_rates.append(ess_per_batch)
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_ess_batch": float(np.mean(ess_rates)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Speculative MCMC Harness")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        hi, ho = res["held_in"], res["held_out"]
        gate_pass = bool(hi["gate_pass"] and ho["gate_pass"] and wall <= MAX_WALL_SEC)
        summary = (
            f"hi_essb={hi['mean_ess_batch']:.3f} hi_swd={hi['mean_swd']:.3f} "
            f"ho_essb={ho['mean_ess_batch']:.3f} ho_swd={ho['mean_swd']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(args.status if gate_pass else "gate_fail", float(hi["score"]), float(ho["score"]), gate_pass, wall, notes)
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(f"[{tag}] held_in_score={hi['score']:.6f} held_out_score={ho['score']:.6f} wall={wall:.2f}s | {summary}")
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError, RuntimeError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
