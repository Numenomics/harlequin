"""[IMMUTABLE] Harness for Project 46: Rare-Event Splitting (T2).

Evaluates rare-event probability estimators P(g(theta) > c) ~ 1e-4 on
known analytical targets. Enforces unbiasedness / bounded relative error
across seeds, valid normalized weights, zero NaNs, and evaluation budget.
Metric: -mean(abs(log10(p_hat / p_true))).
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
from scipy.stats import chi2, norm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_finite_unbiased,
    run_with_timeout,
)

from tail_splitting import run_tail_splitting

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000
N_SEEDS = 8

HELD_IN_TARGETS = ["norm_8d_tail"]
HELD_OUT_TARGETS = ["chi2_10d_tail"]


class RareEventTarget:
    """Analytical rare-event target with P(g(theta) > c) = 1e-4."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.p_true = 1e-4

        if name == "norm_8d_tail":
            self.dim = 8
            rng = np.random.default_rng(4601)
            v = rng.normal(size=self.dim)
            self._dir = v / np.linalg.norm(v)
            self.threshold = float(norm.isf(self.p_true))
        elif name == "chi2_10d_tail":
            self.dim = 10
            self.threshold = float(chi2.isf(self.p_true, df=self.dim))
        else:
            raise ValueError(f"Unknown target: {name}")

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        return -0.5 * np.sum(arr ** 2, axis=-1) - 0.5 * self.dim * np.log(2.0 * np.pi)

    def score_fn(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        if self.name == "norm_8d_tail":
            return arr @ self._dir
        return np.sum(arr ** 2, axis=-1)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    log10_errs, rel_errs = [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        p_hats = []
        for s in range(N_SEEDS):
            target = RareEventTarget(name, MAX_EVALS_PER_TARGET)
            particles, log_weights, p_hat = run_tail_splitting(target, n_particles=4096, seed=460 + 10 * idx + s)
            particles = np.asarray(particles, dtype=np.float64)
            log_weights = np.asarray(log_weights, dtype=np.float64)
            p_hat = float(p_hat)

            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_weights, name=f"{name}_log_weights")
            if not np.isfinite(p_hat) or p_hat <= 0.0:
                raise ValueError(f"Invalid p_hat={p_hat} for {name}")
            if target.eval_count > MAX_EVALS_PER_TARGET:
                raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

            w = np.exp(log_weights - logsumexp(log_weights))
            check_normalized_weights(w)

            p_hats.append(p_hat)
            log10_errs.append(abs(np.log10(p_hat / target.p_true)))
            rel_errs.append(abs(p_hat - target.p_true) / target.p_true)

        unbiased_ok = gate_finite_unbiased(p_hats, target.p_true, tol_sigma=4.0)
        if not unbiased_ok:
            all_ok = False
        if max(abs(np.log10(p / target.p_true)) for p in p_hats) > 1.5:
            all_ok = False

    return {
        "score": float(-np.mean(log10_errs)),
        "mean_log10_err": float(np.mean(log10_errs)),
        "mean_rel_err": float(np.mean(rel_errs)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 46_rare_event_splitting", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
