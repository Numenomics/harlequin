"""Baseline Dual / Score-Based Variational Inference solver (Project 49).

Literature baseline: Standard reverse-KL diagonal Gaussian VI (score-based)
returning (samples, log_q, log_q_fn).
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def fit_dual_sbvi(
    target,
    dim: int,
    n_samples: int = 512,
    seed: int = 0,
    n_steps: int = 80,
    batch_size: int = 64,
    lr: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit diagonal Gaussian VI via score-based reverse-KL."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(dim, dtype=np.float64)
    log_std = np.zeros(dim, dtype=np.float64)

    for _ in range(n_steps):
        z = rng.normal(size=(batch_size, dim))
        std = np.exp(log_std)
        x = mu[None, :] + z * std[None, :]

        grad_lp = target.grad_log_prob_batch(x)
        grad_lq = -z / std[None, :]
        diff_score = grad_lq - grad_lp

        g_mu = np.mean(diff_score, axis=0)
        g_log_std = np.mean(diff_score * (z * std[None, :]), axis=0)

        mu -= lr * np.clip(g_mu, -5.0, 5.0)
        log_std -= lr * np.clip(g_log_std, -5.0, 5.0)
        log_std = np.clip(log_std, -3.0, 3.0)

    std = np.exp(log_std)

    def log_q_fn(x_arr: np.ndarray) -> np.ndarray:
        z_arr = (x_arr - mu[None, :]) / std[None, :]
        return -0.5 * np.sum(z_arr ** 2, axis=-1) - np.sum(np.log(std)) - 0.5 * dim * np.log(2.0 * np.pi)

    z_out = rng.normal(size=(n_samples, dim))
    samples = mu[None, :] + z_out * std[None, :]
    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
