"""[IMMUTABLE] Evaluation harness for 132_quasicrystal_penrose (T2, Functional).

Evaluates posterior functional integrators (log_Z, posterior mean, marginal
variances, and nonlinear cubic-quadratic expectation) under a strict <= 512
target evaluation budget against high-precision quadrature + exact shear truth.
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
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401
from quasicrystal_integrator import estimate_quasicrystal_functionals  # noqa: E402
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    TimeoutError,
    check_no_nans,
    gate_tunable_stability,
    run_with_timeout,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 45.0
MAX_WALL_SEC = 10.0
MAX_EVALS_PER_TARGET = 512

HELD_IN_TARGETS = ["sheared_anharmonic_5d", "tilted_shoulder_6d"]
HELD_OUT_TARGETS = ["correlated_quartic_8d", "bimodal_ridge_8d"]


def _make_orthogonal(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q *= np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q  # det(Q) = +1


class QuasicrystalFunctionalTarget:
    """Rotated + unit-Jacobian sheared non-Gaussian target with exact 1D-quadrature + MC truth."""

    def __init__(self, name: str, max_evals: int = MAX_EVALS_PER_TARGET) -> None:
        self.name = name
        self.max_evals = max_evals
        self.eval_count = 0
        self.grad_count = 0

        if name == "sheared_anharmonic_5d":
            self.dim, seed_t = 5, 11501
            self.a = np.array([1.1, 1.8, 2.5, 1.4, 2.1])
            self.tilt = np.array([0.55, -0.40, 0.30, -0.50, 0.25])
            self.c4 = np.array([0.12, 0.10, 0.08, 0.14, 0.09])
            self.double_well = np.zeros(self.dim)
            self.shear = 0.28
        elif name == "tilted_shoulder_6d":
            self.dim, seed_t = 6, 11502
            self.a = np.array([0.85, 1.5, 2.2, 1.2, 1.9, 2.8])
            self.tilt = np.array([0.80, -0.65, 0.45, -0.35, 0.50, -0.30])
            self.c4 = np.array([0.15, 0.12, 0.08, 0.10, 0.09, 0.07])
            self.double_well = np.array([0.65, 0.0, 0.0, 0.45, 0.0, 0.0])
            self.shear = 0.24
        elif name == "correlated_quartic_8d":
            self.dim, seed_t = 8, 11503
            self.a = np.linspace(0.9, 3.1, 8)
            self.tilt = np.array([0.6, -0.5, 0.4, -0.45, 0.35, -0.3, 0.25, -0.2])
            self.c4 = np.full(8, 0.11)
            self.double_well = np.zeros(8)
            self.shear = 0.26
        elif name == "bimodal_ridge_8d":
            self.dim, seed_t = 8, 11504
            self.a = np.array([0.75, 1.3, 1.9, 2.4, 1.1, 1.7, 2.2, 2.9])
            self.tilt = np.array([0.70, -0.55, 0.35, -0.40, 0.50, -0.25, 0.30, -0.20])
            self.c4 = np.full(8, 0.13)
            self.double_well = np.array([0.85, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            self.shear = 0.25
        else:
            raise ValueError(f"Unknown target: {name}")

        self.q_orth = _make_orthogonal(self.dim, seed_t)
        self.true_log_z, self.true_mean, self.true_var, self.true_quad = self._compute_ground_truth(seed_t)

    def _compute_ground_truth(self, seed_t: int) -> tuple[float, np.ndarray, np.ndarray, float]:
        """Exact 101-point Gauss-Hermite log_Z + 80,000 inverse-CDF draw pushforward moments."""
        gh_x, gh_w = hermgauss(101)
        log_gh_w = np.log(gh_w)

        # Latent 1D potential: lp_d(z) = -0.5*a_d*z^2 + double_well_d*z^2/(1+0.25*z^2) + tilt_d*z - c4_d*z^4
        # Split -0.5 * a_base * z^2 for Gauss-Hermite substitution z = sqrt(2 / a_base) * gh_x
        log_z_total = 0.0
        n_mc = 80_000
        rng = np.random.default_rng(seed_t + 999)
        z_draws = np.empty((n_mc, self.dim), dtype=np.float64)

        grid_1d = np.linspace(-6.5, 6.5, 4001)
        dz = grid_1d[1] - grid_1d[0]

        for d in range(self.dim):
            a_b = 0.5 * self.a[d]
            z_nodes = np.sqrt(2.0 / a_b) * gh_x
            rem_lp = (
                -0.5 * (self.a[d] - a_b) * (z_nodes**2)
                + self.double_well[d] * (z_nodes**2) / (1.0 + 0.25 * (z_nodes**2))
                + self.tilt[d] * z_nodes
                - self.c4[d] * (z_nodes**4)
            )
            log_z_d = float(0.5 * np.log(2.0 / a_b) + logsumexp(log_gh_w + rem_lp))
            log_z_total += log_z_d

            # High-resolution 4001-point spline/piecewise-linear inverse CDF for exact 1D draws
            lp_g = (
                -0.5 * self.a[d] * (grid_1d**2)
                + self.double_well[d] * (grid_1d**2) / (1.0 + 0.25 * (grid_1d**2))
                + self.tilt[d] * grid_1d
                - self.c4[d] * (grid_1d**4)
            )
            p_g = np.exp(lp_g - logsumexp(lp_g))
            cdf = np.cumsum(p_g)
            cdf[0] = 0.0
            cdf /= cdf[-1]
            # Stratified uniform quantiles for ultra-low-noise reference truth
            u_q = (np.arange(n_mc, dtype=np.float64) + rng.uniform(size=n_mc)) / n_mc
            rng.shuffle(u_q)
            z_draws[:, d] = np.interp(u_q, cdf, grid_1d)

        # Forward unit-Jacobian shear + orthogonal rotation (det J = 1 => log_Z unchanged!)
        w = z_draws.copy()
        w[:, 1:] = z_draws[:, 1:] + self.shear * (z_draws[:, :-1] ** 2 - 1.0)
        theta = w @ self.q_orth.T

        true_mean = np.mean(theta, axis=0)
        true_var = np.var(theta, axis=0)
        true_quad = float(np.mean(np.sum(theta**2, axis=-1) + 0.25 * np.sum(theta**3, axis=-1)))
        return log_z_total, true_mean, true_var, true_quad

    def _inverse_transform(self, theta: np.ndarray) -> np.ndarray:
        """Invert theta = w @ Q^T and w_{d} = z_{d} + shear * (z_{d-1}^2 - 1) sequentially."""
        w = theta @ self.q_orth
        z = np.empty_like(w)
        z[:, 0] = w[:, 0]
        for d in range(1, self.dim):
            z[:, d] = w[:, d] - self.shear * (z[:, d - 1] ** 2 - 1.0)
        return z

    def _lpg_batch_raw(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self._inverse_transform(theta)
        denom = 1.0 + 0.25 * (z**2)
        lp_z = (
            -0.5 * self.a[None, :] * (z**2)
            + self.double_well[None, :] * (z**2) / denom
            + self.tilt[None, :] * z
            - self.c4[None, :] * (z**4)
        )
        lp = np.sum(lp_z, axis=-1)

        # d(lp)/dz_d
        grad_z = (
            -self.a[None, :] * z
            + self.double_well[None, :] * (2.0 * z) / (denom**2)
            + self.tilt[None, :]
            - 4.0 * self.c4[None, :] * (z**3)
        )
        # Backprop through z_d = w_d - shear*(z_{d-1}^2 - 1) from d = dim-1 down to 1
        grad_w = grad_z.copy()
        for d in range(self.dim - 1, 0, -1):
            grad_w[:, d - 1] += grad_w[:, d] * (-2.0 * self.shear * z[:, d - 1])
        grad_theta = grad_w @ self.q_orth.T
        return lp, grad_theta

    def log_prob_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        lp, _ = self._lpg_batch_raw(arr)
        return lp

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.eval_count + arr.shape[0] > self.max_evals:
            raise BudgetExceededError(f"Budget ({self.max_evals}) exceeded for '{self.name}'")
        self.eval_count += arr.shape[0]
        self.grad_count += arr.shape[0]
        return self._lpg_batch_raw(arr)


def evaluate_split(target_names: list[str]) -> dict[str, float | bool]:
    total_errs, lz_errs, mean_rmses, var_rmses = [], [], [], []
    gates_ok = True

    for idx, name in enumerate(target_names):
        target = QuasicrystalFunctionalTarget(name, max_evals=MAX_EVALS_PER_TARGET)
        out = estimate_quasicrystal_functionals(target, target.dim, seed=1150 + idx)
        if target.eval_count > MAX_EVALS_PER_TARGET:
            raise BudgetExceededError(f"{name}: {target.eval_count} > {MAX_EVALS_PER_TARGET}")

        lz_hat = float(out["log_z"])
        mean_hat = np.asarray(out["mean"], dtype=np.float64)
        var_hat = np.asarray(out["var"], dtype=np.float64)
        quad_hat = float(out["quad_expect"])

        check_no_nans(np.array([lz_hat, quad_hat]), name=f"{name}_scalars")
        check_no_nans(mean_hat, name=f"{name}_mean")
        check_no_nans(var_hat, name=f"{name}_var")
        if mean_hat.shape != (target.dim,) or var_hat.shape != (target.dim,):
            raise ValueError(f"{name}: invalid moment shapes")
        if np.any(var_hat <= 0.0):
            raise ValueError(f"{name}: non-positive variance estimate")

        lz_err = abs(lz_hat - target.true_log_z)
        m_rmse = float(np.sqrt(np.mean((mean_hat - target.true_mean) ** 2)))
        v_rmse = float(np.sqrt(np.mean((var_hat - target.true_var) ** 2)))
        q_err = abs(quad_hat - target.true_quad)
        tot = lz_err + m_rmse + v_rmse + 0.2 * q_err

        ok = (
            gate_tunable_stability(mean_hat)
            and gate_tunable_stability(var_hat)
            and tot <= 5.0
        )
        gates_ok = gates_ok and ok

        total_errs.append(tot)
        lz_errs.append(lz_err)
        mean_rmses.append(m_rmse)
        var_rmses.append(v_rmse)

    return {
        "score": float(-np.mean(total_errs)),
        "mean_tot_err": float(np.mean(total_errs)),
        "mean_lz_err": float(np.mean(lz_errs)),
        "mean_m_rmse": float(np.mean(mean_rmses)),
        "mean_v_rmse": float(np.mean(var_rmses)),
        "gate_pass": gates_ok,
    }


def run_experiment() -> dict[str, dict[str, float | bool]]:
    return {
        "held_in": evaluate_split(HELD_IN_TARGETS),
        "held_out": evaluate_split(HELD_OUT_TARGETS),
    }


def main() -> None:
    from shared.harness_cli import run_harness_cli
    run_harness_cli(run_experiment, RESULTS_FILE, "Evaluate 132_quasicrystal_penrose", DEFAULT_TIMEOUT_SEC, MAX_WALL_SEC)


if __name__ == "__main__":
    main()
