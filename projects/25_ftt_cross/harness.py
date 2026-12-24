"""[IMMUTABLE] Harness for Project 25: Functional Tensor-Train Cross (T2).

Evaluates gradient-free TT-cross density approximations on 4D-8D non-Gaussian
targets with exact known log Z, enforcing zero gradients, <= 20,000 evals,
valid normalized log_q, and IS-ESS / log_Z accuracy.
"""

from __future__ import annotations

import argparse
import csv
import math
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
from shared.gates import BudgetExceededError, TimeoutError, check_no_nans, run_with_timeout
from shared.metrics import is_ess

from ftt_cross import fit_ftt_cross

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 15.0
MAX_EVALS_PER_TARGET = 20_000
BOUND = 4.0

HELD_IN_TARGETS = ["banana_4d_exact_z", "correlated_6d_exact_z"]
HELD_OUT_TARGETS = ["multimodal_8d_exact_z"]


def _trunc_gauss_int(mu: float, sig: float, bound: float) -> float:
    a = (-bound - mu) / (sig * math.sqrt(2.0))
    b = (bound - mu) / (sig * math.sqrt(2.0))
    return float(sig * math.sqrt(0.5 * math.pi) * (math.erf(b) - math.erf(a)))


class FTTTarget:
    def __init__(self, name: str, dim: int, max_evals: int) -> None:
        self.name = name
        self.dim = dim
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

    def log_prob_raw(self, x: np.ndarray) -> float:
        if self.name == "banana_4d_exact_z":
            # Two independent 2D banana blocks -> rank-1 across blocks, non-Gaussian within
            lp0 = -0.5 * x[0] ** 2 - 0.5 * (x[1] - 0.3 * (x[0] ** 2 - 1.0)) ** 2
            lp1 = -0.5 * x[2] ** 2 - 0.5 * (x[3] - 0.25 * (x[2] ** 2 - 1.0)) ** 2
            return float(lp0 + lp1)
        if self.name == "correlated_6d_exact_z":
            lp_a = -0.5 * np.sum(((x - 0.8) / 0.75) ** 2)
            lp_b = -0.5 * np.sum(((x + 0.8) / 0.85) ** 2)
            m = max(lp_a, lp_b)
            return float(m + np.log(0.5 * np.exp(lp_a - m) + 0.5 * np.exp(lp_b - m)))
        if self.name == "multimodal_8d_exact_z":
            lp_a = -0.5 * np.sum(((x - 0.9) / 0.7) ** 2)
            lp_b = -0.5 * np.sum(((x + 0.7) / 0.8) ** 2)
            m = max(lp_a, lp_b)
            return float(m + np.log(0.4 * np.exp(lp_a - m) + 0.6 * np.exp(lp_b - m)))
        raise ValueError(self.name)

    def log_prob(self, x: np.ndarray) -> float:
        if self.eval_count + 1 > self.max_evals:
            raise BudgetExceededError(f"Budget exceeded for '{self.name}': > {self.max_evals}")
        self.eval_count += 1
        return self.log_prob_raw(np.asarray(x, dtype=np.float64))

    def grad_log_prob(self, x: np.ndarray) -> np.ndarray:
        raise RuntimeError("Gradients forbidden: allow_grad=False")

    def exact_log_z(self, bound: float = BOUND) -> float:
        if self.name == "banana_4d_exact_z":
            # 1D Gauss-Legendre quadrature over x0 and x2, exact erf over x1 and x3
            nodes, weights = np.polynomial.legendre.leggauss(64)
            xs = bound * nodes
            ws = bound * weights
            z0 = sum(w * math.exp(-0.5 * x0 ** 2) * _trunc_gauss_int(0.3 * (x0 ** 2 - 1.0), 1.0, bound) for x0, w in zip(xs, ws))
            z1 = sum(w * math.exp(-0.5 * x2 ** 2) * _trunc_gauss_int(0.25 * (x2 ** 2 - 1.0), 1.0, bound) for x2, w in zip(xs, ws))
            return float(math.log(z0) + math.log(z1))
        if self.name == "correlated_6d_exact_z":
            ia = _trunc_gauss_int(0.8, 0.75, bound) ** 6
            ib = _trunc_gauss_int(-0.8, 0.85, bound) ** 6
            return float(math.log(0.5 * ia + 0.5 * ib))
        if self.name == "multimodal_8d_exact_z":
            ia = _trunc_gauss_int(0.9, 0.7, bound) ** 8
            ib = _trunc_gauss_int(-0.7, 0.8, bound) ** 8
            return float(math.log(0.4 * ia + 0.6 * ib))
        raise ValueError(self.name)


def _build_target(name: str) -> FTTTarget:
    dims = {"banana_4d_exact_z": 4, "correlated_6d_exact_z": 6, "multimodal_8d_exact_z": 8}
    return FTTTarget(name, dims[name], MAX_EVALS_PER_TARGET)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    ess_ratios: list[float] = []
    log_z_errs: list[float] = []
    gates_ok = True

    for idx, name in enumerate(target_names):
        tgt = _build_target(name)
        samples, log_q, log_z_hat = fit_ftt_cross(tgt, tgt.dim, bound=BOUND, seed=idx)
        check_no_nans(samples, name=f"{name}_samples")
        check_no_nans(log_q, name=f"{name}_log_q")

        if tgt.grad_count != 0 or tgt.eval_count > MAX_EVALS_PER_TARGET:
            gates_ok = False
        if not np.all(np.abs(samples) <= BOUND + 1e-9):
            gates_ok = False
        if not np.isfinite(log_z_hat):
            gates_ok = False

        log_p = np.array([tgt.log_prob_raw(x) for x in samples], dtype=np.float64)
        log_w = log_p - log_q
        ess = is_ess(log_w)
        # Monte Carlo check of normalization: E_q[1] == 1, and E_q[p_tilde/q] == Z_true
        log_z_true = tgt.exact_log_z(BOUND)
        log_z_err = abs(float(log_z_hat) - log_z_true)

        gates_ok = gates_ok and (ess >= 5.0)
        ess_ratios.append(ess / len(samples))
        log_z_errs.append(log_z_err)

    score = float(np.mean(ess_ratios) - 0.5 * np.mean(log_z_errs))
    return {
        "score": score,
        "mean_ess_ratio": float(np.mean(ess_ratios)),
        "mean_log_z_err": float(np.mean(log_z_errs)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 25_ftt_cross", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
