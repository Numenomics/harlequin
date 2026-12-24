"""[IMMUTABLE] Harness for Project 45: Streaming Assimilation SMC (T2).

Evaluates sequential/streaming SMC vs cold-restart IS/SMC across T = 5
incoming data batches D_1, ..., D_5. Enforces exact terminal posterior
accuracy (bounded SWD and mean error via gate_asymptotic_exact), valid
normalized weights, zero NaNs, and evaluation budget.
Metric: -(total_evals / 1000.0 + 2.0 * terminal_swd).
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

import shared  # noqa: F401
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import sliced_wasserstein_distance

from streaming_smc import run_streaming_smc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000
N_PARTICLES = 512

HELD_IN_TARGETS = ["stream_linreg_6d"]
HELD_OUT_TARGETS = ["stream_linreg_10d"]


class StreamingBayesTarget:
    """Sequential Bayesian linear regression with T = 5 incoming batches."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.n_batches = 5
        self.batch_obs = 6
        self.sigma_y = 1.0

        if name == "stream_linreg_6d":
            self.dim = 6
            seed = 4501
        elif name == "stream_linreg_10d":
            self.dim = 10
            seed = 4502
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed)
        self.theta_true = rng.normal(0.0, 0.7, size=self.dim)
        self.batches: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(self.n_batches):
            X = rng.normal(0.0, 0.6, size=(self.batch_obs, self.dim))
            y = X @ self.theta_true + rng.normal(0.0, self.sigma_y, size=self.batch_obs)
            self.batches.append((X, y))

        X_all = np.vstack([b[0] for b in self.batches])
        y_all = np.concatenate([b[1] for b in self.batches])
        prec = np.eye(self.dim) + (X_all.T @ X_all) / (self.sigma_y ** 2)
        self._post_cov = np.linalg.inv(prec)
        self._post_mean = self._post_cov @ ((X_all.T @ y_all) / (self.sigma_y ** 2))

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return -0.5 * np.sum(arr ** 2, axis=-1) - 0.5 * self.dim * np.log(2.0 * np.pi)

    def log_likelihood_batch(self, batch_idx: int, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        X, y = self.batches[batch_idx]
        resid = arr @ X.T - y[None, :]  # (N, M)
        return -0.5 / (self.sigma_y ** 2) * np.sum(resid ** 2, axis=-1) - 0.5 * len(y) * np.log(2.0 * np.pi * (self.sigma_y ** 2))

    def sample_terminal_reference(self, n_samples: int = 2048, seed: int = 9945) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self._post_mean, self._post_cov, size=n_samples)


class _MeteredStreamingOracle:
    """Strict oracle wrapper exposing only dim, n_batches, log_prior, log_likelihood_batch, and budget."""

    def __init__(self, target: StreamingBayesTarget) -> None:
        self._target = target

    @property
    def dim(self) -> int:
        return self._target.dim

    @property
    def n_batches(self) -> int:
        return self._target.n_batches

    @property
    def eval_count(self) -> int:
        return self._target.eval_count

    @property
    def max_evals(self) -> int:
        return self._target.max_evals

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        return self._target.log_prior(theta)

    def log_likelihood_batch(self, batch_idx: int, theta: np.ndarray) -> np.ndarray:
        return self._target.log_likelihood_batch(batch_idx, theta)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, evals_list, swds = [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = StreamingBayesTarget(name, MAX_EVALS_PER_TARGET)
        oracle = _MeteredStreamingOracle(target)
        particles, log_weights, log_z_hat = run_streaming_smc(oracle, n_particles=N_PARTICLES, seed=450 + idx)
        particles = np.asarray(particles, dtype=np.float64)
        log_weights = np.asarray(log_weights, dtype=np.float64)
        check_no_nans(particles, name=f"{name}_particles")
        check_no_nans(log_weights, name=f"{name}_log_weights")
        if not np.isfinite(float(log_z_hat)):
            raise ValueError(f"Non-finite log_Z_hat: {log_z_hat}")
        if particles.shape != (N_PARTICLES, target.dim):
            raise ValueError(f"Expected ({N_PARTICLES}, {target.dim}), got {particles.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Eval budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        log_w_norm = log_weights - logsumexp(log_weights)
        w = np.exp(log_w_norm)
        check_normalized_weights(w)

        rng = np.random.default_rng(7745 + idx)
        resamp_idx = rng.choice(N_PARTICLES, size=2048, replace=True, p=w)
        post_draws = particles[resamp_idx]
        ref = target.sample_terminal_reference(2048, seed=9945 + idx)

        swd = sliced_wasserstein_distance(post_draws, ref, seed=45 + idx)
        mom_err = float(np.linalg.norm(np.mean(post_draws, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        ok = gate_asymptotic_exact(swd, mom_err, max_swd=1.5, max_moment_err=1.5)
        if not ok:
            all_ok = False

        score = -(target.eval_count / 1000.0 + 2.0 * swd)
        scores.append(score)
        evals_list.append(float(target.eval_count))
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_evals": float(np.mean(evals_list)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    hi = evaluate_split(HELD_IN_TARGETS)
    ho = evaluate_split(HELD_OUT_TARGETS)
    return {"held_in": hi, "held_out": ho}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 45_streaming_assimilation", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
