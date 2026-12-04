"""Dual / Score-Based Variational Inference solver (Project 49).

Full-rank Gaussian VI optimized with reverse-KL using score-based gradients.
Uses a Cholesky parameterization for an exact normalized log_q.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _chol_from_logdiag(log_diag: np.ndarray, offdiag: np.ndarray, dim: int) -> np.ndarray:
    """Build lower-triangular Cholesky factor from parameters."""
    L = np.zeros((dim, dim), dtype=np.float64)
    idx = np.tril_indices(dim, k=-1)
    L[idx] = offdiag
    L[np.diag_indices(dim)] = np.exp(log_diag)
    return L


def fit_dual_sbvi(
    target,
    dim: int,
    n_samples: int = 512,
    seed: int = 0,
    n_steps: int = 100,
    batch_size: int = 64,
    lr: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit full-rank Gaussian VI via reverse-KL with score-based gradients.

    Uses a Cholesky parameterization q(x)=N(mu, L L^T) with exact normalized log_q.
    """
    rng = np.random.default_rng(seed)
    mu = np.zeros(dim, dtype=np.float64)
    log_diag = np.zeros(dim, dtype=np.float64)
    offdiag = np.zeros(dim * (dim - 1) // 2, dtype=np.float64)

    # Adam state
    m_mu = np.zeros_like(mu)
    v_mu = np.zeros_like(mu)
    m_ld = np.zeros_like(log_diag)
    v_ld = np.zeros_like(log_diag)
    m_od = np.zeros_like(offdiag)
    v_od = np.zeros_like(offdiag)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    # Diagonal warm-start for stability.
    warm_steps = 50
    std_diag = np.ones(dim, dtype=np.float64)
    for _ in range(warm_steps):
        z = rng.normal(size=(batch_size, dim))
        x = mu[None, :] + z * std_diag[None, :]
        grad_lp = target.grad_log_prob_batch(x)
        grad_lq = -z / std_diag[None, :]
        diff = grad_lq - grad_lp
        g_mu = np.mean(diff, axis=0)
        g_log_std = np.mean(diff * (z * std_diag[None, :]), axis=0) + 0.001 * (std_diag**2 - 1.0)
        mu -= 0.08 * np.clip(g_mu, -5.0, 5.0)
        log_std = np.log(std_diag) - 0.08 * np.clip(g_log_std, -5.0, 5.0)
        log_std = np.clip(log_std, -3.0, 2.0)
        std_diag = np.exp(log_std)

    log_diag = np.log(std_diag)

    for t in range(1, n_steps + 1):
        L = _chol_from_logdiag(log_diag, offdiag, dim)
        z = rng.normal(size=(batch_size, dim))
        x = mu[None, :] + (z @ L.T)

        grad_lp = target.grad_log_prob_batch(x)

        # Reverse-KL reparameterization gradients:
        # grad_mu KL = -E[s_p(x)]
        # grad_L  KL = -E[s_p(x)^T z] - inv(L)^T
        g_mu = -np.mean(grad_lp, axis=0)
        g_L = -(grad_lp.T @ z) / batch_size
        LinvT = np.linalg.solve(L, np.eye(dim)).T
        g_L = g_L - LinvT

        g_log_diag = np.diag(g_L) * np.diag(L) + 1e-3 * (np.exp(log_diag) - 1.0)
        g_offdiag = g_L[np.tril_indices(dim, k=-1)]

        m_mu = beta1 * m_mu + (1 - beta1) * g_mu
        v_mu = beta2 * v_mu + (1 - beta2) * (g_mu ** 2)
        mu = mu - lr * (m_mu / (1 - beta1 ** t)) / (np.sqrt(v_mu / (1 - beta2 ** t)) + eps_adam)

        m_ld = beta1 * m_ld + (1 - beta1) * g_log_diag
        v_ld = beta2 * v_ld + (1 - beta2) * (g_log_diag ** 2)
        log_diag = log_diag - lr * (m_ld / (1 - beta1 ** t)) / (np.sqrt(v_ld / (1 - beta2 ** t)) + eps_adam)

        m_od = beta1 * m_od + (1 - beta1) * g_offdiag
        v_od = beta2 * v_od + (1 - beta2) * (g_offdiag ** 2)
        offdiag = offdiag - lr * (m_od / (1 - beta1 ** t)) / (np.sqrt(v_od / (1 - beta2 ** t)) + eps_adam)

        log_diag = np.clip(log_diag, -4.0, 2.0)
        offdiag = np.clip(offdiag, -3.0, 3.0)

    L = _chol_from_logdiag(log_diag, offdiag, dim)
    cov = L @ L.T
    cov = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(cov + 1e-8 * np.eye(dim))

    def log_q_fn(x_arr: np.ndarray) -> np.ndarray:
        x_arr = np.atleast_2d(np.asarray(x_arr, dtype=np.float64))
        xc = x_arr - mu[None, :]
        z_arr = np.linalg.solve(L, xc.T).T
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        return -0.5 * np.sum(z_arr ** 2, axis=-1) - 0.5 * logdet - 0.5 * dim * np.log(2.0 * np.pi)

    z_out = rng.normal(size=(n_samples, dim))
    samples = mu[None, :] + z_out @ L.T
    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
