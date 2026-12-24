"""[IMMUTABLE] Harness for Project 37: Topological Wormholes (T2).

Evaluates multimodal MCMC samplers on separated Gaussian-mixture targets
(gmm_4mode_10d, gmm_8mode_20d). Enforces bounded SWD / mode_tvd, zero NaNs,
and evaluation budget while scoring mode-switching rate, mode TVD, and SWD.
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
from shared import get_cache_dir
from shared.gates import (
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import mode_weight_tvd, sliced_wasserstein_distance
from shared.targets import get_target

from wormhole_sampler import run_wormhole_sampler

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 50_000

HELD_IN_TARGETS = ["gmm_4mode_10d"]
HELD_OUT_TARGETS = ["gmm_8mode_20d"]


class FastGMMTarget:
    """Fast NumPy wrapper matching shared.targets GMM definitions and budget."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        base = get_target(name)
        self.name = name
        self.dim = base.dim
        self.centers = np.asarray(base.mode_centers, dtype=np.float64)
        self.weights = np.asarray(base.true_weights, dtype=np.float64)
        self.log_weights = np.log(self.weights)
        self.sigma = 0.6
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

    def _lpg_raw(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        inv_var = 1.0 / (self.sigma ** 2)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi * (self.sigma ** 2))
        diff = x[None, :] - self.centers  # (K, D)
        comp_lp = -0.5 * inv_var * np.sum(diff ** 2, axis=-1) + log_norm + self.log_weights
        lp = float(logsumexp(comp_lp))
        resp = np.exp(comp_lp - lp)
        grad = np.sum(resp[:, None] * (-inv_var * diff), axis=0)
        return lp, grad

    def log_prob(self, x: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        lp, _ = self._lpg_raw(np.asarray(x, dtype=np.float64))
        return lp

    def log_prob_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}'")
        self.eval_count += 1
        self.grad_count += 1
        return self._lpg_raw(np.asarray(x, dtype=np.float64))


def _compute_mode_switch_rate(chains: np.ndarray, centers: np.ndarray) -> float:
    """Fraction of consecutive steps where a chain switches nearest mode."""
    # chains: (C, N, D), centers: (K, D)
    dists = np.linalg.norm(chains[:, :, None, :] - centers[None, None, :, :], axis=-1)
    labels = np.argmin(dists, axis=-1)  # (C, N)
    switches = np.mean(labels[:, 1:] != labels[:, :-1])
    return float(switches)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    scores, switch_rates, tvds, swds = [], [], [], []
    all_ok = True
    for idx, name in enumerate(target_names):
        target = FastGMMTarget(name, MAX_EVALS_PER_TARGET)
        chains = np.asarray(run_wormhole_sampler(target, target.dim, seed=370 + idx), dtype=np.float64)
        check_no_nans(chains, name=f"{name}_chains")
        if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[2] != target.dim:
            raise ValueError(f"Expected (C>=2, N, {target.dim}), got {chains.shape}")
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"Budget exceeded: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        flat = chains.reshape(-1, target.dim)
        ref = np.load(get_cache_dir() / "targets" / f"{name}.npz")["samples"]
        swd = sliced_wasserstein_distance(flat, ref, seed=37 + idx)
        mom_err = float(np.linalg.norm(np.mean(flat, axis=0) - np.mean(ref, axis=0)) / np.sqrt(target.dim))
        tvd = mode_weight_tvd(flat, target.centers, target.weights)
        switch_rate = _compute_mode_switch_rate(chains, target.centers)

        ok = gate_asymptotic_exact(swd, mom_err, max_swd=2.5, max_moment_err=2.5)
        all_ok = all_ok and ok

        scores.append(switch_rate - 2.0 * tvd - 0.2 * swd)
        switch_rates.append(switch_rate)
        tvds.append(tvd)
        swds.append(swd)

    return {
        "score": float(np.mean(scores)),
        "mean_switch": float(np.mean(switch_rates)),
        "mean_tvd": float(np.mean(tvds)),
        "mean_swd": float(np.mean(swds)),
        "gate_pass": bool(all_ok),
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {"held_in": evaluate_split(HELD_IN_TARGETS), "held_out": evaluate_split(HELD_OUT_TARGETS)}


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 37_topological_wormholes", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
