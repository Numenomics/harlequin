"""Baseline Rare-Event Splitting solver (Project 46).

Literature baseline: Naive defensive Importance Sampling with an isotropic
inflated Gaussian proposal N(0, sigma_prop^2 I) estimating P(g(theta) > c).
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def run_tail_splitting(
    target,
    n_particles: int = 4096,
    seed: int = 0,
    prop_scale: float = 1.30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run naive inflated-scale Importance Sampling for P(g(theta) > c)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    particles = rng.normal(0.0, prop_scale, size=(n_particles, dim))

    log_p = target.log_prior(particles)
    log_q = (
        -0.5 * np.sum(particles ** 2, axis=-1) / (prop_scale ** 2)
        - 0.5 * dim * np.log(2.0 * np.pi * (prop_scale ** 2))
    )
    log_w = log_p - log_q
    g_vals = target.score_fn(particles)
    is_hit = g_vals > target.threshold

    w_unnorm = np.exp(log_w - np.max(log_w))
    p_hat = float(np.sum(w_unnorm * is_hit) / np.sum(w_unnorm))
    p_hat = max(p_hat, 1e-12)

    log_w_norm = log_w - logsumexp(log_w)
    return particles, log_w_norm, p_hat
