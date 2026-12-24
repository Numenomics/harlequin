"""[IMMUTABLE] Harness for Project 17: Cross-Dimensional RJMCMC (T2).

Evaluates trans-dimensional samplers on nested Bayesian linear regression models
K in {1, 2, 3} with exact analytical posterior model probabilities p(M_k | D).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, run_with_timeout

from jump_map import run_rjmcmc

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 80_000

HELD_IN_TARGETS = ["nested_reg_easy", "nested_reg_ambiguous"]
HELD_OUT_TARGETS = ["nested_reg_k3"]


@dataclass
class NestedRegressionTarget:
    name: str
    X: np.ndarray
    y: np.ndarray
    sigma_y: float
    sigma_b: float
    max_k: int = 3

    def log_joint_raw(self, k: int, beta_k: np.ndarray) -> float:
        Xk = self.X[:, :k]
        resid = self.y - Xk @ beta_k
        n = self.X.shape[0]
        ll = -0.5 * np.sum(resid ** 2) / (self.sigma_y ** 2) - 0.5 * n * np.log(2.0 * np.pi * self.sigma_y ** 2)
        lp = -0.5 * np.sum(beta_k ** 2) / (self.sigma_b ** 2) - 0.5 * k * np.log(2.0 * np.pi * self.sigma_b ** 2)
        return float(ll + lp - np.log(self.max_k))

    def exact_model_probs(self) -> np.ndarray:
        n = self.X.shape[0]
        log_ev = np.zeros((self.max_k,), dtype=np.float64)
        for idx, k in enumerate(range(1, self.max_k + 1)):
            Xk = self.X[:, :k]
            Lam = (Xk.T @ Xk) / (self.sigma_y ** 2) + np.eye(k) / (self.sigma_b ** 2)
            rhs = (Xk.T @ self.y) / (self.sigma_y ** 2)
            m = np.linalg.solve(Lam, rhs)
            _, log_det_lam = np.linalg.slogdet(Lam)
            quad = np.sum(self.y ** 2) / (self.sigma_y ** 2) - float(m @ Lam @ m)
            log_ev[idx] = (
                -0.5 * n * np.log(2.0 * np.pi * self.sigma_y ** 2)
                - 0.5 * k * np.log(self.sigma_b ** 2)
                - 0.5 * log_det_lam
                - 0.5 * quad
            )
        log_ev -= np.max(log_ev)
        probs = np.exp(log_ev)
        return probs / np.sum(probs)


def _build_target(name: str) -> NestedRegressionTarget:
    if name == "nested_reg_easy":
        rng = np.random.default_rng(1701)
        X = rng.normal(size=(30, 3))
        y = X @ np.array([1.2, 0.8, 0.0]) + rng.normal(0.0, 0.6, size=(30,))
        return NestedRegressionTarget(name, X, y, sigma_y=0.6, sigma_b=1.0)
    if name == "nested_reg_ambiguous":
        rng = np.random.default_rng(1702)
        X = rng.normal(size=(24, 3))
        y = X @ np.array([1.0, 0.35, 0.25]) + rng.normal(0.0, 0.8, size=(24,))
        return NestedRegressionTarget(name, X, y, sigma_y=0.8, sigma_b=0.8)
    if name == "nested_reg_k3":
        rng = np.random.default_rng(1703)
        X = rng.normal(size=(28, 3))
        X[:, 2] = 0.5 * X[:, 1] + 0.866 * X[:, 2]
        y = X @ np.array([1.0, 0.6, 0.55]) + rng.normal(0.0, 0.7, size=(28,))
        return NestedRegressionTarget(name, X, y, sigma_y=0.7, sigma_b=0.9)
    raise ValueError(f"Unknown target: {name}")


class RJMCMCBudgetWrapper:
    def __init__(self, target: NestedRegressionTarget, max_evals: int) -> None:
        self.target = target
        self.max_evals = max_evals
        self.eval_count = 0

    def log_joint(self, k: int, beta_k: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.target.name}': > {self.max_evals}")
        self.eval_count += 1
        return self.target.log_joint_raw(int(k), np.asarray(beta_k, dtype=np.float64))


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    switch_rates: list[float] = []
    tvds: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        tgt = _build_target(name)
        wrapper = RJMCMCBudgetWrapper(tgt, MAX_EVALS_PER_TARGET)
        k_chains, beta_chains = run_rjmcmc(wrapper.log_joint, tgt.sigma_b, max_k=tgt.max_k, seed=idx)
        check_no_nans(beta_chains, name=f"{name}_beta")

        if not np.all((k_chains >= 1) & (k_chains <= tgt.max_k)):
            gates_ok = False

        true_probs = tgt.exact_model_probs()
        emp_probs = np.bincount(k_chains.ravel() - 1, minlength=tgt.max_k).astype(np.float64) / k_chains.size
        model_tvd = float(0.5 * np.sum(np.abs(emp_probs - true_probs)))
        switch_rate = float(np.mean(k_chains[:, 1:] != k_chains[:, :-1]))

        gates_ok = gates_ok and (model_tvd <= 0.08)
        switch_rates.append(switch_rate)
        tvds.append(model_tvd)

    score = float(np.mean(switch_rates) - 3.0 * np.mean(tvds))
    return {
        "score": score,
        "mean_switch_rate": float(np.mean(switch_rates)),
        "mean_tvd": float(np.mean(tvds)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 17_cross_dim_rjmcmc", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
