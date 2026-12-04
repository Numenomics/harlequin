"""Baseline solver for Project 79: Sheaf Atlas (T2, Tractable Density).

Baseline: Multi-start L-BFGS-B + naive Laplace mixture importance sampling
returning exact normalized global mixture log_q.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def fit_and_sample_sheaf_atlas(
    target: Any,
    dim: int,
    seed: int = 0,
    n_charts: int = 8,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a multi-chart Laplace Gaussian mixture and return (samples, exact_log_q)."""
    rng = np.random.default_rng(seed)

    def neg_val_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = target.value_and_grad(x)
        return -lp, -g

    centers = np.zeros((n_charts, dim), dtype=np.float64)
    scales = np.ones((n_charts, dim), dtype=np.float64)

    for k in range(n_charts):
        x0 = rng.normal(0.0, 1.0, size=dim)
        res = minimize(
            neg_val_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-4.0, 4.0)] * dim,
            options={"maxiter": 18},
        )
        mu = res.x
        centers[k] = mu

        # Diagonal Hessian via central finite-difference of gradient (2*dim or 1+dim evals)
        eps = 1e-3
        diag_h = np.zeros(dim, dtype=np.float64)
        _, g0 = target.value_and_grad(mu)
        for d in range(min(dim, 4)):
            e = np.zeros(dim)
            e[d] = eps
            _, g1 = target.value_and_grad(mu + e)
            diag_h[d] = max(-(g1[d] - g0[d]) / eps, 0.25)
        if dim > 4:
            diag_h[4:] = np.maximum(np.mean(diag_h[:4]), 0.5)
        scales[k] = np.clip(1.0 / np.sqrt(diag_h), 0.25, 2.5)

    # Uniform mixture weights over charts
    log_weights = np.full(n_charts, -np.log(n_charts), dtype=np.float64)

    comp_idx = rng.integers(0, n_charts, size=n_samples)
    samples = centers[comp_idx] + scales[comp_idx] * rng.normal(size=(n_samples, dim))

    # Exact normalized mixture log_q(x)
    diff = samples[:, None, :] - centers[None, :, :]
    inv_var = 1.0 / (scales[None, :, :] ** 2)
    log_det = np.sum(np.log(scales), axis=-1)[None, :]
    log_comp = (
        -0.5 * np.sum(diff * diff * inv_var, axis=-1)
        - log_det
        - 0.5 * dim * np.log(2.0 * np.pi)
        + log_weights[None, :]
    )
    log_q = logsumexp(log_comp, axis=-1)
    return samples, log_q
