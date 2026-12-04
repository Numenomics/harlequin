"""Baseline solver for Project 89: Spectral Fokker-Planck (T3, Functional).

Baseline: Deterministic Gauss-Hermite quadrature around the MAP (zero random
draws during solve) on 2D-6D skewed and multimodal targets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def solve_spectral_fp(target: Any, dim: int) -> dict[str, Any]:
    """Deterministically estimate mean, cov, q95, and log_Z via Gauss-Hermite around MAP."""
    def neg_val_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = target.value_and_grad(x)
        return -lp, -g

    res = minimize(neg_val_grad, np.zeros(dim), method="L-BFGS-B", jac=True, options={"maxiter": 30})
    mu = res.x

    # Diagonal Hessian at MAP
    eps = 1e-3
    _, g0 = target.value_and_grad(mu)
    diag_h = np.zeros(dim, dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim)
        e[d] = eps
        _, g1 = target.value_and_grad(mu + e)
        diag_h[d] = max(-(g1[d] - g0[d]) / eps, 0.2)
    scale = 1.0 / np.sqrt(diag_h)

    # Tensor-product Gauss-Hermite quadrature (order chosen to stay fast in 2D-6D)
    order = 7 if dim <= 2 else (5 if dim <= 4 else 3)
    xs_1d, ws_1d = np.polynomial.hermite_e.hermegauss(order)
    log_ws_1d = np.log(ws_1d) - 0.5 * np.log(2.0 * np.pi)

    grids = np.meshgrid(*([xs_1d] * dim), indexing="ij")
    z_pts = np.stack([g.ravel() for g in grids], axis=-1)  # (Q, D)
    w_grids = np.meshgrid(*([log_ws_1d] * dim), indexing="ij")
    log_w_gh = np.sum(np.stack([w.ravel() for w in w_grids], axis=-1), axis=-1)

    x_pts = mu[None, :] + scale[None, :] * z_pts
    # Importance weight: p_unnorm(x) / q_gh(x) * w_gh
    # Since q_gh(x) = N(x; mu, diag(scale^2)), log_w_total = log_p(x) - log_q_gh(x) + log_w_gh
    log_p = target.log_prob_batch(x_pts)
    log_q_gh = (
        -0.5 * np.sum(z_pts * z_pts, axis=-1)
        - np.sum(np.log(scale))
        - 0.5 * dim * np.log(2.0 * np.pi)
    )
    log_weights = log_p - log_q_gh + log_w_gh
    log_z = float(logsumexp(log_weights))
    probs = np.exp(log_weights - log_z)

    mean = np.sum(probs[:, None] * x_pts, axis=0)
    diff = x_pts - mean[None, :]
    cov = (diff * probs[:, None]).T @ diff

    # Weighted 95th percentile along coordinate 0
    order_idx = np.argsort(x_pts[:, 0])
    cdf = np.cumsum(probs[order_idx])
    q95_idx = int(np.searchsorted(cdf, 0.95))
    q95 = float(x_pts[order_idx[min(q95_idx, len(order_idx) - 1)], 0])

    return {
        "mean": mean,
        "cov": cov,
        "q95": q95,
        "log_Z": log_z,
    }
