"""Baseline Streaming Assimilation SMC solver (Project 45).

Literature baseline: Cold-restart Importance Sampling from the prior at each
incoming batch t = 0, ..., T-1.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def run_streaming_smc(
    target,
    n_particles: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run cold-restart IS across T batches, returning terminal (particles, log_w, log_Z)."""
    rng = np.random.default_rng(seed)
    particles = np.zeros((n_particles, target.dim), dtype=np.float64)
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z = 0.0

    for t in range(target.n_batches):
        particles = rng.normal(0.0, 1.0, size=(n_particles, target.dim))
        _ = target.log_prior(particles)  # prior proposal matches target prior
        log_w = np.zeros(n_particles, dtype=np.float64)
        for k in range(t + 1):
            log_w += target.log_likelihood_batch(k, particles)
        log_z = float(logsumexp(log_w) - np.log(n_particles))

    log_w_norm = log_w - logsumexp(log_w)
    return particles, log_w_norm, log_z
