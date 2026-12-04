"""Baseline solver for Project 76: Pade Continuation (T4, Functional).

Baseline: High-temperature-only (beta <= 0.35) Pade-[1/1] analytic continuation
of thermodynamic expectations (log_Z, mean, var) from beta in [0, 0.35] to beta=1.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _pade_11_extrapolate(betas: np.ndarray, vals: np.ndarray, target_beta: float = 1.0) -> np.ndarray:
    """Fit a [1/1] Pade approximant around the midpoint of betas and evaluate at target_beta."""
    b0 = float(betas[1])
    h = float(betas[2] - betas[1])
    y0 = vals[1]
    dy = (vals[2] - vals[0]) / (2.0 * h)
    d2y = (vals[2] - 2.0 * vals[1] + vals[0]) / (h * h)

    # y(b) ~ (a0 + a1 * dz) / (1 + c1 * dz), dz = b - b0
    # y'(0) = a1 - a0*c1 = dy; y''(0) = -2*c1*(a1 - a0*c1) = -2*c1*dy = d2y
    c1 = np.where(np.abs(dy) > 1e-10, -0.5 * d2y / dy, 0.0)
    # Regularize denominator pole away from [0, 1]
    dz = target_beta - b0
    denom = 1.0 + c1 * dz
    safe_c1 = np.where(np.abs(denom) > 0.15, c1, 0.0)
    a1 = dy + y0 * safe_c1
    return (y0 + a1 * dz) / (1.0 + safe_c1 * dz)


def estimate_pade_continuation(
    tempered_target: Any,
    dim: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Estimate beta=1 log_Z, mean, and variance using only beta <= 0.35 queries."""
    betas = np.array([0.05, 0.20, 0.35], dtype=np.float64)
    mean_betas = np.zeros((len(betas), dim), dtype=np.float64)
    var_betas = np.zeros((len(betas), dim), dtype=np.float64)
    du_betas = np.zeros(len(betas), dtype=np.float64)

    for i, beta in enumerate(betas):
        stats = tempered_target.query_high_temp(float(beta), n_samples=1500, seed=seed + 17 * i)
        mean_betas[i] = stats["mean"]
        var_betas[i] = stats["var"]
        du_betas[i] = stats["mean_log_lik"]

    # Extrapolate E[log_lik]_beta via Pade-[1/1] and integrate from 0 to 1
    grid = np.linspace(0.0, 1.0, 41)
    du_pred = np.array([float(_pade_11_extrapolate(betas, du_betas, float(b))) for b in grid])
    log_z = float(tempered_target.log_z_prior + np.trapezoid(du_pred, grid))

    est_mean = _pade_11_extrapolate(betas, mean_betas, 1.0)
    est_var = np.maximum(_pade_11_extrapolate(betas, var_betas, 1.0), 1e-4)

    return {
        "log_Z": log_z,
        "mean": est_mean,
        "var": est_var,
    }
