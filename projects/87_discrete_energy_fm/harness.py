"""[IMMUTABLE] Harness for Project 87: Discrete Energy Flow Matching (T2, Weighted Particles).

Evaluates discrete samplers / energy-based flow matching on enumerable binary
Ising and factor models with exact known log Z.
Hard Gate: Unbiased log_Z across seeds, finite normalized weights, zero NaNs,
wall <= 10s.
Metric: mean(ess/M) - 0.5 * mean(err_logz).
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

from discrete_energy_fm import run_discrete_energy_fm
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    check_unbiased_z,
    run_with_timeout,
)
from shared.metrics import is_ess

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000
N_SEEDS = 3

HELD_IN_TARGETS = ["ising_8d", "ising_10d"]
HELD_OUT_TARGETS = ["ising_factor_10d", "ising_12d"]


class EnumerableIsingTarget:
    """Enumerable binary Ising / factor model on {0, 1}^D with exact log_Z."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "ising_8d":
            self.dim, seed_t, self.factor_w = 8, 8701, 0.0
        elif name == "ising_10d":
            self.dim, seed_t, self.factor_w = 10, 8702, 0.0
        elif name == "ising_factor_10d":
            self.dim, seed_t, self.factor_w = 10, 8703, 0.45
        elif name == "ising_12d":
            self.dim, seed_t, self.factor_w = 12, 8704, 0.30
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        j_raw = rng.normal(0.0, 0.25, size=(self.dim, self.dim))
        self.J = 0.5 * (j_raw + j_raw.T)
        np.fill_diagonal(self.J, 0.0)
        self.h = rng.normal(0.0, 0.25, size=self.dim)

        # Exact 2^D enumeration for ground truth log_Z
        n_states = 1 << self.dim
        bits = ((np.arange(n_states)[:, None] >> np.arange(self.dim)) & 1).astype(np.float64)
        lps = self._raw_log_prob_batch(bits)
        self.log_z_true = float(logsumexp(lps))

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")

    def _raw_log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        s = 2.0 * x - 1.0
        quad = 0.5 * np.sum((s @ self.J) * s, axis=-1)
        lin = s @ self.h
        fac = self.factor_w * (s[:, 0] * s[:, 1] * s[:, 2]) if self.factor_w != 0.0 else 0.0
        return quad + lin + fac

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.grad_count += arr.shape[0]
        s = 2.0 * arr - 1.0
        lp = self._raw_log_prob_batch(arr)
        g_s = s @ self.J + self.h[None, :]
        if self.factor_w != 0.0:
            g_s[:, 0] += self.factor_w * s[:, 1] * s[:, 2]
            g_s[:, 1] += self.factor_w * s[:, 0] * s[:, 2]
            g_s[:, 2] += self.factor_w * s[:, 0] * s[:, 1]
        return lp, 2.0 * g_s


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    err_logzs: list[float] = []
    gates_ok = True

    for t_idx, name in enumerate(target_names):
        log_z_ests = []
        target_ess = []
        target_err = []
        for s_idx in range(N_SEEDS):
            target = EnumerableIsingTarget(name)
            particles, log_w, log_z_hat = run_discrete_energy_fm(target, target.dim, seed=8700 + 10 * t_idx + s_idx)
            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_w, name=f"{name}_log_w")
            if not np.isfinite(log_z_hat):
                raise ValueError(f"{name}: non-finite log_z_hat")

            weights = np.exp(log_w - logsumexp(log_w))
            check_normalized_weights(weights)

            log_z_ests.append(log_z_hat)
            target_ess.append(is_ess(log_w) / len(particles))
            target_err.append(abs(log_z_hat - target.log_z_true))

        gates_ok = gates_ok and check_unbiased_z(log_z_ests, target.log_z_true, tol_sigma=5.0)
        ess_ratios.append(float(np.mean(target_ess)))
        err_logzs.append(float(np.mean(target_err)))

    score = float(np.mean(ess_ratios) - 0.5 * np.mean(err_logzs))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_err_logz": float(np.mean(err_logzs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 87_discrete_energy_fm", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
