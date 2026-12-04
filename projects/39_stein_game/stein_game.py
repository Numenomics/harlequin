"""Baseline Stein Game / KSD Pushforward solver (Project 39).

Literature baseline: Linear pushforward generator G_phi(z) = mu + exp(log_std) * z
trained by amortized IMQ-kernel Stein updates against target scores.
"""

from __future__ import annotations

import numpy as np


def _imq_stein_direction(x: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Compute IMQ-kernel Stein RKHS direction phi*(x_i) without diagonal collapse."""
    b, d = x.shape
    diff = x[:, None, :] - x[None, :, :]  # x_i - x_j, (B, B, D)
    sq_dist = np.sum(diff ** 2, axis=-1)  # (B, B)
    inv_2d = 1.0 / (2.0 * d)
    base = 1.0 + inv_2d * sq_dist
    k = base ** (-0.5)
    np.fill_diagonal(k, 0.0)  # U-statistic: exclude i == j self-attraction

    attract = k.T @ scores  # (B, D)
    # grad_{x_j} k(x_j, x_i) = inv_2d * base^(-1.5) * (x_i - x_j)
    dk = inv_2d * (base ** (-1.5))
    np.fill_diagonal(dk, 0.0)
    repulse = np.sum(diff * dk[:, :, None], axis=1)  # (B, D)
    return (attract + repulse) / max(b - 1, 1)


def fit_and_sample_stein_game(
    target,
    dim: int,
    n_samples: int = 512,
    seed: int = 0,
    n_steps: int = 120,
    batch_size: int = 64,
    lr: float = 0.06,
) -> np.ndarray:
    """Fit diagonal-linear pushforward G_phi(z) via amortized IMQ-Stein updates."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(dim, dtype=np.float64)
    log_std = np.zeros(dim, dtype=np.float64)
    m_mu = np.zeros(dim, dtype=np.float64)
    v_mu = np.zeros(dim, dtype=np.float64)
    m_ls = np.zeros(dim, dtype=np.float64)
    v_ls = np.zeros(dim, dtype=np.float64)

    for step in range(1, n_steps + 1):
        z = rng.normal(size=(batch_size, dim))
        std = np.exp(log_std)
        x = mu[None, :] + z * std[None, :]
        scores = target.grad_log_prob_batch(x)

        phi = _imq_stein_direction(x, scores)
        g_mu = np.mean(phi, axis=0)
        g_ls = np.mean(phi * (z * std[None, :]), axis=0)

        m_mu = 0.9 * m_mu + 0.1 * g_mu
        v_mu = 0.999 * v_mu + 0.001 * (g_mu ** 2)
        m_ls = 0.9 * m_ls + 0.1 * g_ls
        v_ls = 0.999 * v_ls + 0.001 * (g_ls ** 2)

        mu += lr * (m_mu / (1.0 - 0.9 ** step)) / (np.sqrt(v_mu / (1.0 - 0.999 ** step)) + 1e-8)
        log_std += lr * (m_ls / (1.0 - 0.9 ** step)) / (np.sqrt(v_ls / (1.0 - 0.999 ** step)) + 1e-8)
        log_std = np.clip(log_std, -2.5, 2.5)

    z_out = rng.normal(size=(n_samples, dim))
    return mu[None, :] + z_out * np.exp(log_std)[None, :]
