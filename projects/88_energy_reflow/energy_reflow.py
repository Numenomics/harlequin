"""Baseline solver for Project 88: Energy Reflow (T2, Tractable Density).

Baseline: Single-step affine/Laplace pushforward flow x_1 = mu + L * x_0 with
exact tractable log|det grad T| and normalized log_q for IS polishing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize


def fit_and_sample_energy_reflow(
    target: Any,
    dim: int,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 1-step affine pushforward T(x_0) = mu + scale * x_0 and return (x_1, exact_log_q)."""
    rng = np.random.default_rng(seed)

    def neg_val_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = target.value_and_grad(x)
        return -lp, -g

    res = minimize(neg_val_grad, np.zeros(dim), method="L-BFGS-B", jac=True, options={"maxiter": 25})
    mu = res.x

    # Diagonal Laplace scale
    eps = 1e-3
    _, g0 = target.value_and_grad(mu)
    diag_h = np.zeros(dim, dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim)
        e[d] = eps
        _, g1 = target.value_and_grad(mu + e)
        diag_h[d] = max(-(g1[d] - g0[d]) / eps, 0.1)
    scale = np.clip(1.0 / np.sqrt(diag_h), 0.2, 3.0)

    # Strictly 1-step pushforward from base N(0, I)
    x0 = rng.normal(0.0, 1.0, size=(n_samples, dim))
    x1 = mu[None, :] + scale[None, :] * x0
    log_p0 = -0.5 * np.sum(x0 * x0, axis=-1) - 0.5 * dim * np.log(2.0 * np.pi)
    log_abs_det = float(np.sum(np.log(scale)))
    log_q = log_p0 - log_abs_det
    return x1, log_q
