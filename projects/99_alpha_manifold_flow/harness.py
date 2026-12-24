"""[IMMUTABLE] Evaluation harness for 99_alpha_manifold_flow (T2, Tractable Density).

Evaluates reverse-KL natural-gradient Gaussian VI (alpha = -1) vs alpha-divergence
manifold flows on multimodal and skewed targets under a strict <= 2,000 eval cap.
Hard Gate: Valid normalized log_q, <= 2,000 target evals during fit, zero NaNs,
wall <= 10s.
Metric: mean(ess/M) - 0.5 * mean(mode_tvd_or_swd).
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

from alpha_manifold_flow import fit_and_sample_alpha_flow  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    run_with_timeout,
)
from shared.metrics import is_ess, mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_FIT_EVALS = 2000
N_IMPORTANCE_SAMPLES = 1000

HELD_IN_TARGETS = ["bimodal_gmm_4d", "skew_banana_4d"]
HELD_OUT_TARGETS = ["trimodal_gmm_6d", "skew_student_6d"]


class AlphaManifoldTarget:
    """Multimodal GMM and skewed targets with strict <= 2,000 eval budget."""

    allow_grad: bool = True

    def __init__(self, name: str, max_evals: int = MAX_FIT_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0
        self.centers: np.ndarray | None = None
        self.weights: np.ndarray | None = None

        if name == "bimodal_gmm_4d":
            self.dim, self.kind, seed_t = 4, "gmm", 9901
            self.centers = np.zeros((2, self.dim))
            self.centers[0, 0], self.centers[1, 0] = -1.6, 1.6
            self.weights = np.array([0.35, 0.65])
            self.sigma = 0.65
            self.true_log_z = 0.0
        elif name == "skew_banana_4d":
            self.dim, self.kind, seed_t = 4, "banana", 9902
            self.true_log_z = 0.0
        elif name == "trimodal_gmm_6d":
            self.dim, self.kind, seed_t = 6, "gmm", 9903
            self.centers = np.zeros((3, self.dim))
            self.centers[0, :2] = [-1.5, 0.0]
            self.centers[1, :2] = [1.4, 1.3]
            self.centers[2, :2] = [1.4, -1.3]
            self.weights = np.array([0.3, 0.4, 0.3])
            self.sigma = 0.65
            self.true_log_z = 0.0
        elif name == "skew_student_6d":
            self.dim, self.kind, seed_t = 6, "skew_t", 9904
            self.true_log_z = 0.0
        else:
            raise ValueError(f"Unknown target: {name}")

        self.ref_samples = self._sample_reference(2000, seed=seed_t + 50)

    def _sample_reference(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.kind == "gmm":
            idx = rng.choice(len(self.weights), size=n, p=self.weights)
            return self.centers[idx] + rng.normal(0.0, self.sigma, size=(n, self.dim))
        if self.kind == "banana":
            x = rng.normal(0.0, 1.0, size=(n, self.dim))
            x[:, 1] = 0.4 * (x[:, 0] ** 2 - 1.0) + 0.6 * x[:, 1]
            return x
        # skew_t: sinh-arcsinh skewed normal (exact Jacobian = 1 + 0.3*cosh? No, simple cubic-like skew)
        # Use z_0 ~ N(0, 1), z_{1:} ~ N(0.35 * z_0^2, 1) -> exact log_Z = 0.0!
        z = rng.normal(0.0, 1.0, size=(n, self.dim))
        z[:, 1:] += 0.35 * (z[:, :1] ** 2 - 1.0)
        return z

    def raw_log_prob_batch(self, arr: np.ndarray) -> np.ndarray:
        if self.kind == "gmm":
            diff = arr[:, None, :] - self.centers[None, :, :]
            sq = np.sum(diff**2, axis=-1)
            comp_lp = (
                np.log(self.weights)[None, :]
                - 0.5 * sq / (self.sigma**2)
                - self.dim * np.log(np.sqrt(2.0 * np.pi) * self.sigma)
            )
            return logsumexp(comp_lp, axis=-1)
        if self.kind == "banana":
            x0 = arr[:, 0]
            x1 = arr[:, 1]
            u1 = (x1 - 0.4 * (x0**2 - 1.0)) / 0.6
            rest = arr[:, 2:]
            lp = (
                -0.5 * (x0**2)
                - 0.5 * (u1**2)
                - np.log(0.6)
                - 0.5 * np.sum(rest**2, axis=-1)
                - 0.5 * self.dim * np.log(2.0 * np.pi)
            )
            return lp
        # skew_t
        z0 = arr[:, 0]
        shift = 0.35 * (z0[:, None] ** 2 - 1.0)
        u = arr[:, 1:] - shift
        return -0.5 * (z0**2) - 0.5 * np.sum(u**2, axis=-1) - 0.5 * self.dim * np.log(2.0 * np.pi)

    def _raw_log_prob_and_grad(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp = self.raw_log_prob_batch(arr)
        if self.kind == "gmm":
            diff = arr[:, None, :] - self.centers[None, :, :]
            sq = np.sum(diff**2, axis=-1)
            comp_lp = (
                np.log(self.weights)[None, :]
                - 0.5 * sq / (self.sigma**2)
                - self.dim * np.log(np.sqrt(2.0 * np.pi) * self.sigma)
            )
            resp = np.exp(comp_lp - logsumexp(comp_lp, axis=-1, keepdims=True))
            grad = -np.sum(resp[:, :, None] * (diff / (self.sigma**2)), axis=1)
            return lp, grad
        if self.kind == "banana":
            x0 = arr[:, 0]
            x1 = arr[:, 1]
            u1 = (x1 - 0.4 * (x0**2 - 1.0)) / 0.6
            grad = -arr.copy()
            grad[:, 0] = -x0 + u1 * (0.8 * x0 / 0.6)
            grad[:, 1] = -u1 / 0.6
            return lp, grad
        z0 = arr[:, 0]
        shift = 0.35 * (z0[:, None] ** 2 - 1.0)
        u = arr[:, 1:] - shift
        grad = np.zeros_like(arr)
        grad[:, 0] = -z0 + np.sum(u, axis=-1) * (0.70 * z0)
        grad[:, 1:] = -u
        return lp, grad

    @property
    def total_calls(self) -> int:
        return self.eval_count + self.grad_count

    def _check_budget(self, n: int) -> None:
        if self.total_calls + n > self.max_evals:
            raise BudgetExceededError(f"Fit budget ({self.max_evals}) exceeded for '{self.name}'")

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        return self.raw_log_prob_batch(arr)

    def value_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self._check_budget(arr.shape[0])
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._raw_log_prob_and_grad(arr)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = AlphaManifoldTarget(name, max_evals=MAX_FIT_EVALS)
        samples, log_q = fit_and_sample_alpha_flow(
            target, target.dim, n_samples=N_IMPORTANCE_SAMPLES, seed=9900 + idx
        )
        if target.total_calls > MAX_FIT_EVALS:
            raise BudgetExceededError(f"{name}: used {target.total_calls} > {MAX_FIT_EVALS}")

        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_IMPORTANCE_SAMPLES, target.dim):
            raise ValueError(f"{name}: expected {(N_IMPORTANCE_SAMPLES, target.dim)}, got {samples.shape}")
        if log_q.shape != (N_IMPORTANCE_SAMPLES,):
            raise ValueError(f"{name}: expected ({N_IMPORTANCE_SAMPLES},), got {log_q.shape}")

        log_p = target.raw_log_prob_batch(samples)
        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")

        log_z_hat = float(logsumexp(log_w) - np.log(len(log_w)))
        if abs(log_z_hat - target.true_log_z) > 3.0:
            gates_ok = False

        ess = is_ess(log_w)
        w_norm = np.exp(log_w - logsumexp(log_w))
        rng = np.random.default_rng(9950 + idx)
        res_idx = rng.choice(len(samples), size=len(samples), replace=True, p=w_norm)
        resampled = samples[res_idx]

        if target.centers is not None and target.weights is not None:
            metric_err = mode_weight_tvd(resampled, target.centers, target.weights)
        else:
            metric_err = sliced_wasserstein_distance(resampled, target.ref_samples, n_projections=64, seed=idx)

        ess_ratios.append(ess / len(samples))
        errs.append(metric_err)

    score = float(np.mean(ess_ratios) - 0.5 * np.mean(errs))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_err": float(np.mean(errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 99_alpha_manifold_flow", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
