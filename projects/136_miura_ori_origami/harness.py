"""[IMMUTABLE] Evaluation harness for 136_miura_ori_origami (T2, Tractable Density).

Evaluates gradient-free tractable-density proposals on sharp non-differentiable
V-chevron, W-accordion pleat, ReLU polyhedral cone, and multi-hinge origami
posteriors (exact true_log_z = 0.0) under <= 1,200 log-density evaluations.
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
from miura_ori_origami import fit_and_sample_miura_ori  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_FIT_EVALS = 1200
N_IMPORTANCE_SAMPLES = 1000

HELD_IN_TARGETS = ["miura_chevron_5d", "w_accordion_pleat_6d"]
HELD_OUT_TARGETS = ["relu_polyhedral_cone_6d", "double_pleat_origami_8d"]


class OrigamiCreaseTarget:
    """Piecewise-affine folded pushforward of N(0, I_D) with exact log_Z = 0.0."""

    allow_grad: bool = False

    def __init__(self, name: str, max_evals: int = MAX_FIT_EVALS) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.true_log_z = 0.0

        if name == "miura_chevron_5d":
            self.dim, seed_t = 5, 11901
        elif name == "w_accordion_pleat_6d":
            self.dim, seed_t = 6, 11902
        elif name == "relu_polyhedral_cone_6d":
            self.dim, seed_t = 6, 11903
        elif name == "double_pleat_origami_8d":
            self.dim, seed_t = 8, 11904
        else:
            raise ValueError(f"Unknown target: {name}")

        self.ref_samples = self._sample_exact(2500, seed=seed_t + 51)

    def _forward_fold(self, z: np.ndarray) -> np.ndarray:
        x = np.empty_like(z)
        if self.name == "miura_chevron_5d":
            x[:, 0] = np.where(z[:, 0] >= 0.0, 1.65 * z[:, 0], 0.85 * z[:, 0])
            x[:, 1] = 0.20 * z[:, 1] + 1.30 * np.abs(x[:, 0]) - 1.05
            x[:, 2] = 0.24 * z[:, 2] - 0.85 * np.abs(x[:, 0] - 0.55) + 0.50
            x[:, 3:] = 0.55 * z[:, 3:]
        elif self.name == "w_accordion_pleat_6d":
            x[:, 0] = 1.45 * z[:, 0]
            x[:, 1] = 0.19 * z[:, 1] + 1.25 * np.abs(np.abs(x[:, 0]) - 1.15) - 0.65
            x[:, 2] = 0.25 * z[:, 2] + 0.75 * np.abs(x[:, 0]) - 0.60
            x[:, 3:] = 0.52 * z[:, 3:]
        elif self.name == "relu_polyhedral_cone_6d":
            x[:, 0] = np.where(z[:, 0] >= 0.0, 1.55 * z[:, 0], 1.05 * z[:, 0])
            x[:, 1] = 0.21 * z[:, 1] + 1.35 * np.maximum(0.0, x[:, 0]) - 0.45 * np.maximum(0.0, -x[:, 0]) - 0.4
            x[:, 2] = 0.23 * z[:, 2] + 0.95 * np.maximum(0.0, x[:, 1] - 0.25) - 0.35
            x[:, 3:] = 0.55 * z[:, 3:]
        else:  # double_pleat_origami_8d
            x[:, 0] = 1.35 * z[:, 0]
            x[:, 1] = 0.21 * z[:, 1] + 1.15 * np.abs(x[:, 0]) - 0.90
            x[:, 2] = np.where(z[:, 2] >= 0.0, 1.50 * z[:, 2], 0.90 * z[:, 2])
            x[:, 3] = 0.22 * z[:, 3] - 1.10 * np.abs(x[:, 2] - 0.40) + 0.70
            x[:, 4:] = 0.56 * z[:, 4:]
        return x

    def _raw_log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        z = np.empty_like(x)
        if self.name == "miura_chevron_5d":
            s0 = np.where(x[:, 0] >= 0.0, 1.65, 0.85)
            z[:, 0] = x[:, 0] / s0
            z[:, 1] = (x[:, 1] - (1.30 * np.abs(x[:, 0]) - 1.05)) / 0.20
            z[:, 2] = (x[:, 2] - (-0.85 * np.abs(x[:, 0] - 0.55) + 0.50)) / 0.24
            z[:, 3:] = x[:, 3:] / 0.55
            log_j = np.log(s0) + np.log(0.20) + np.log(0.24) + (self.dim - 3) * np.log(0.55)
        elif self.name == "w_accordion_pleat_6d":
            z[:, 0] = x[:, 0] / 1.45
            z[:, 1] = (x[:, 1] - (1.25 * np.abs(np.abs(x[:, 0]) - 1.15) - 0.65)) / 0.19
            z[:, 2] = (x[:, 2] - (0.75 * np.abs(x[:, 0]) - 0.60)) / 0.25
            z[:, 3:] = x[:, 3:] / 0.52
            log_j = np.full(len(x), np.log(1.45) + np.log(0.19) + np.log(0.25) + (self.dim - 3) * np.log(0.52))
        elif self.name == "relu_polyhedral_cone_6d":
            s0 = np.where(x[:, 0] >= 0.0, 1.55, 1.05)
            z[:, 0] = x[:, 0] / s0
            m1 = 1.35 * np.maximum(0.0, x[:, 0]) - 0.45 * np.maximum(0.0, -x[:, 0]) - 0.4
            z[:, 1] = (x[:, 1] - m1) / 0.21
            m2 = 0.95 * np.maximum(0.0, x[:, 1] - 0.25) - 0.35
            z[:, 2] = (x[:, 2] - m2) / 0.23
            z[:, 3:] = x[:, 3:] / 0.55
            log_j = np.log(s0) + np.log(0.21) + np.log(0.23) + (self.dim - 3) * np.log(0.55)
        else:
            z[:, 0] = x[:, 0] / 1.35
            z[:, 1] = (x[:, 1] - (1.15 * np.abs(x[:, 0]) - 0.90)) / 0.21
            s2 = np.where(x[:, 2] >= 0.0, 1.50, 0.90)
            z[:, 2] = x[:, 2] / s2
            z[:, 3] = (x[:, 3] - (-1.10 * np.abs(x[:, 2] - 0.40) + 0.70)) / 0.22
            z[:, 4:] = x[:, 4:] / 0.56
            log_j = np.log(1.35) + np.log(0.21) + np.log(s2) + np.log(0.22) + (self.dim - 4) * np.log(0.56)

        return -0.5 * np.sum(z**2, axis=-1) - 0.5 * self.dim * np.log(2.0 * np.pi) - log_j

    def _sample_exact(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return self._forward_fold(rng.standard_normal((n, self.dim)))

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Fit budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        return self._raw_log_prob_batch(arr)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios, khats, swds = [], [], []
    gates_ok = True
    for idx, name in enumerate(target_names):
        target = OrigamiCreaseTarget(name, max_evals=MAX_FIT_EVALS)
        samples, log_q = fit_and_sample_miura_ori(
            target, target.dim, n_samples=N_IMPORTANCE_SAMPLES, seed=1190 + idx
        )
        if target.eval_count > MAX_FIT_EVALS:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_FIT_EVALS}")
        samples = np.asarray(samples, dtype=np.float64)
        log_q = np.asarray(log_q, dtype=np.float64)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")
        if samples.shape != (N_IMPORTANCE_SAMPLES, target.dim) or log_q.shape != (N_IMPORTANCE_SAMPLES,):
            raise ValueError(f"{name}: invalid shape")

        log_p = target._raw_log_prob_batch(samples)
        log_w = log_p - log_q
        check_no_nans(log_w, name=f"{name}_log_w")
        log_z_hat = float(logsumexp(log_w) - np.log(len(log_w)))
        ess = is_ess(log_w)
        k_hat = pareto_khat(log_w)

        w_norm = np.exp(log_w - logsumexp(log_w))
        rng = np.random.default_rng(11950 + idx)
        res_idx = rng.choice(len(samples), size=len(samples), replace=True, p=w_norm)
        resampled = samples[res_idx]
        swd = sliced_wasserstein_distance(resampled, target.ref_samples, n_projections=64, seed=idx)
        mean_err = float(
            np.linalg.norm(np.mean(resampled, axis=0) - np.mean(target.ref_samples, axis=0))
            / np.sqrt(target.dim)
        )
        ok = (
            abs(log_z_hat - target.true_log_z) <= 2.0
            and np.isfinite(k_hat)
            and gate_asymptotic_exact(swd, mean_err, max_swd=2.5, max_moment_err=2.5)
        )
        gates_ok = gates_ok and ok
        ess_ratios.append(ess / len(samples))
        khats.append(k_hat)
        swds.append(swd)

    score = float(np.mean(ess_ratios) - 0.15 * np.mean(np.minimum(khats, 2.0)) - 0.5 * np.mean(swds))
    return {
        "score": score,
        "mean_ess": float(np.mean(ess_ratios)),
        "mean_khat": float(np.mean(khats)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 136_miura_ori_origami", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
