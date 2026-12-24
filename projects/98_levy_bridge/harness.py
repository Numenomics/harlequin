"""[IMMUTABLE] Evaluation harness for 98_levy_bridge (T2, Weighted Particles).

Evaluates Gaussian AIS/diffusion vs heavy-tailed Levy-bridge / alpha-stable
samplers on Cauchy and Student-t (nu = 1.0, 1.5, 2.5) targets with known log_Z.
Hard Gate: Unbiased log_Z across seeds on heavy-tailed targets, finite
normalized weights, zero NaNs, wall <= 10s.
Metric: mean(ess/M) - 0.5 * tail_q99_err - 0.2 * err_logz.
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

from levy_bridge import run_levy_bridge  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    run_with_timeout,
)
from shared.metrics import is_ess  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 120_000
N_PARTICLES = 256
N_SEEDS = 3

HELD_IN_TARGETS = ["cauchy_2d", "student_t_1p5_4d"]
HELD_OUT_TARGETS = ["student_t_2p5_6d", "cauchy_4d"]


class HeavyTailTarget:
    """Multivariate Cauchy and Student-t targets with exact known log_Z."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "cauchy_2d":
            self.dim, self.nu, self.true_log_z, seed_t = 2, 1.0, 1.5, 9801
        elif name == "student_t_1p5_4d":
            self.dim, self.nu, self.true_log_z, seed_t = 4, 1.5, -1.2, 9802
        elif name == "student_t_2p5_6d":
            self.dim, self.nu, self.true_log_z, seed_t = 6, 2.5, 2.0, 9803
        elif name == "cauchy_4d":
            self.dim, self.nu, self.true_log_z, seed_t = 4, 1.0, -0.8, 9804
        else:
            raise ValueError(f"Unknown target: {name}")

        rng = np.random.default_rng(seed_t)
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.dim, self.dim)))
        eigs = np.geomspace(0.5, 2.5, self.dim)
        self.cov = q_mat @ np.diag(eigs) @ q_mat.T
        self.prec = q_mat @ np.diag(1.0 / eigs) @ q_mat.T
        self.chol = np.linalg.cholesky(self.cov)
        self.mu = rng.uniform(-0.8, 0.8, size=self.dim)
        _, self.logdet_cov = np.linalg.slogdet(self.cov)
        self.log_norm_const = float(
            gammaln(0.5 * (self.nu + self.dim))
            - gammaln(0.5 * self.nu)
            - 0.5 * self.dim * np.log(self.nu * np.pi)
            - 0.5 * self.logdet_cov
        )
        self.ref_samples = self._sample_reference(4000, seed=seed_t + 50)
        self.ref_q99 = float(np.quantile(np.linalg.norm(self.ref_samples - self.mu[None, :], axis=-1), 0.99))

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(n, self.dim)) @ self.chol.T
        chi2 = rng.chisquare(self.nu, size=(n, 1))
        return self.mu[None, :] + z / np.sqrt(chi2 / self.nu)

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
        d = arr - self.mu[None, :]
        quad = np.sum((d @ self.prec) * d, axis=-1)
        return self.true_log_z + self.log_norm_const - 0.5 * (self.nu + self.dim) * np.log1p(quad / self.nu)

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        d = arr - self.mu[None, :]
        pd = d @ self.prec
        quad = np.sum(pd * d, axis=-1)
        lp = self.true_log_z + self.log_norm_const - 0.5 * (self.nu + self.dim) * np.log1p(quad / self.nu)
        coef = -(self.nu + self.dim) / (self.nu + quad)
        grad = coef[:, None] * pd
        return lp, grad


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, v_sorted))


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    q99_errs: list[float] = []
    logz_errs: list[float] = []
    gates_ok = True

    for t_idx, name in enumerate(target_names):
        log_zs = []
        t_ess = []
        t_q99 = []
        target = HeavyTailTarget(name)
        for s in range(N_SEEDS):
            t_run = HeavyTailTarget(name)
            out = run_levy_bridge(t_run, t_run.dim, n_particles=N_PARTICLES, seed=9800 + t_idx * 10 + s)
            particles = np.asarray(out["particles"], dtype=np.float64)
            log_w = np.asarray(out["log_weights"], dtype=np.float64)
            log_z = float(out["log_Z"])

            check_no_nans(particles, name=f"{name}_particles")
            check_no_nans(log_w, name=f"{name}_log_w")
            if not np.isfinite(log_z):
                raise ValueError(f"{name}: non-finite log_Z")

            w_norm = np.exp(log_w - logsumexp(log_w))
            check_normalized_weights(w_norm)
            ess = is_ess(log_w)
            t_ess.append(ess / len(particles))
            log_zs.append(log_z)

            radii = np.linalg.norm(particles - target.mu[None, :], axis=-1)
            est_q99 = _weighted_quantile(radii, w_norm, 0.99)
            rel_q99_err = abs(est_q99 - target.ref_q99) / max(target.ref_q99, 1.0)
            t_q99.append(rel_q99_err)

        z_bias = abs(float(np.mean(log_zs)) - target.true_log_z)
        z_std = float(np.std(log_zs))
        gates_ok = gates_ok and (z_bias <= max(1.5, 3.0 * z_std + 0.5))
        ess_ratios.append(float(np.mean(t_ess)))
        q99_errs.append(float(np.mean(t_q99)))
        logz_errs.append(z_bias)

    score = float(np.mean(ess_ratios) - 0.5 * np.mean(q99_errs) - 0.2 * np.mean(logz_errs))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_q99_err": float(np.mean(q99_errs)),
        "mean_err_logz": float(np.mean(logz_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 98_levy_bridge", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
