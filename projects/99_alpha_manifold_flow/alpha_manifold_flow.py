"""[MUTABLE] Baseline reverse-KL natural-gradient Gaussian VI for 99_alpha_manifold_flow.

Optimizes a diagonal Gaussian q(x) = N(mu, diag(sigma^2)) via reverse-KL
(alpha = -1) natural-gradient updates within <= 2,000 target evaluations,
returning samples and exact normalized log_q for IS polishing.
"""

from __future__ import annotations

import numpy as np


def fit_and_sample_alpha_flow(
    target,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit reverse-KL natural-gradient Gaussian VI (<= 2,000 evals) and sample."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(dim, dtype=np.float64)
    log_std = np.zeros(dim, dtype=np.float64)

    batch_size = 32
    n_steps = 30  # 30 * 32 * 2 (val+grad) = 1,920 <= 2,000 evals
    lr = 0.08

    for _ in range(n_steps):
        eps = rng.normal(0.0, 1.0, size=(batch_size, dim))
        std = np.exp(log_std)
        x = mu[None, :] + eps * std[None, :]
        _, grad_lp = target.value_and_grad_batch(x)

        # Reverse-KL ELBO gradients: d/dmu = E[grad_lp], d/d(log_std) = E[grad_lp * eps * std] + 1
        g_mu = np.mean(grad_lp, axis=0)
        g_log_std = np.mean(grad_lp * eps * std[None, :], axis=0) + 1.0

        # Natural-gradient preconditioning for diagonal Gaussian: F_mu = 1/std^2, F_log_std = 2
        mu += lr * (std**2) * np.clip(g_mu, -10.0, 10.0)
        log_std += lr * 0.5 * np.clip(g_log_std, -5.0, 5.0)
        log_std = np.clip(log_std, -2.5, 1.5)

    std = np.exp(log_std)
    z = rng.normal(0.0, 1.0, size=(n_samples, dim))
    samples = mu[None, :] + z * std[None, :]
    log_q = (
        -0.5 * np.sum(z**2, axis=-1)
        - np.sum(log_std)
        - 0.5 * dim * np.log(2.0 * np.pi)
    )
    return samples, log_q
