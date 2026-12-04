"""Baseline solver for Project 65: Warp Bridge (T2, Functional).

Baseline: Standard Importance Sampling / Meng-Wong Bridge Sampling evidence
estimator (<= 1,000 target evaluations) using a Laplace-fitted Gaussian
proposal.
"""

from __future__ import annotations

import numpy as np


def _fit_laplace_proposal(target, rng: np.random.Generator, n_grad: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Find approximate mode via Adam and estimate diagonal scale."""
    dim = target.dim
    x = rng.normal(0.0, 0.3, size=(dim,))
    m = np.zeros(dim)
    v = np.zeros(dim)
    lr = 0.08
    for t in range(1, n_grad + 1):
        _, g = target.value_and_grad(x)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        m_hat = m / (1.0 - 0.9**t)
        v_hat = v / (1.0 - 0.999**t)
        x = x + lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Estimate diagonal curvature via finite differences on grad (2*dim evals)
    eps = 1e-3
    diag_prec = np.ones(dim)
    for d in range(dim):
        if target.total_calls + 2 > target.max_evals - 200:
            break
        dx = np.zeros(dim)
        dx[d] = eps
        g_p = target.grad_log_prob(x + dx)
        g_m = target.grad_log_prob(x - dx)
        h_dd = -(g_p[d] - g_m[d]) / (2.0 * eps)
        diag_prec[d] = max(float(h_dd), 0.1)
    scales = 1.0 / np.sqrt(diag_prec)
    return x, scales


def estimate_log_z(target, seed: int = 0) -> float:
    """Estimate log normalizing constant log Z within target.max_evals (<= 1,000)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    mu, scales = _fit_laplace_proposal(target, rng, n_grad=60)

    remaining = max(target.max_evals - target.total_calls, 1)
    n_samples = min(remaining, 700)
    samples = mu[None, :] + rng.normal(0.0, 1.0, size=(n_samples, dim)) * scales[None, :]

    log_q = -0.5 * np.sum(((samples - mu[None, :]) / scales[None, :]) ** 2, axis=-1) - np.sum(
        np.log(scales * np.sqrt(2.0 * np.pi))
    )
    log_p = target.log_prob_batch(samples)
    log_w = log_p - log_q
    max_lw = float(np.max(log_w))
    log_z_hat = max_lw + float(np.log(np.mean(np.exp(log_w - max_lw))))
    return log_z_hat
