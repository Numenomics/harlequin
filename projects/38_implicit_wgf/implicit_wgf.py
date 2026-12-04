"""Baseline Implicit WGF solver (Project 38).

Literature baseline: Amortized diagonal-linear pushforward generator
G_phi(z) = mu + sigma * z fitted via reverse-KL score matching without target samples.
"""

from __future__ import annotations

import numpy as np


def fit_and_sample_wgf(
    target,
    dim: int,
    n_samples: int = 512,
    seed: int = 0,
    n_steps: int = 80,
    batch_size: int = 64,
    lr: float = 0.08,
) -> np.ndarray:
    """Fit diagonal-Gaussian pushforward G(z) = mu + exp(log_std) * z via reverse-KL."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(dim, dtype=np.float64)
    log_std = np.zeros(dim, dtype=np.float64)

    for _ in range(n_steps):
        z = rng.normal(size=(batch_size, dim))
        std = np.exp(log_std)
        x = mu[None, :] + z * std[None, :]

        grad_lp = target.grad_log_prob_batch(x)  # (B, D)
        # Reverse-KL gradient: E_z[ (grad_log_q - grad_log_p) * dx/dphi ]
        # For x = mu + std * z, grad_log_q(x) = -z / std
        grad_lq = -z / std[None, :]
        diff_score = grad_lq - grad_lp  # (B, D)

        g_mu = np.mean(diff_score, axis=0)
        g_log_std = np.mean(diff_score * (z * std[None, :]), axis=0)

        mu -= lr * np.clip(g_mu, -5.0, 5.0)
        log_std -= lr * np.clip(g_log_std, -5.0, 5.0)
        log_std = np.clip(log_std, -3.0, 3.0)

    z_out = rng.normal(size=(n_samples, dim))
    return mu[None, :] + z_out * np.exp(log_std)[None, :]
