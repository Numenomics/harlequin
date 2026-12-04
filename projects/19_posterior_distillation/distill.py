"""Baseline posterior distillation via naive uniform thinning.

This is the mutable solver file for ``projects/19_posterior_distillation/``.
"""

from __future__ import annotations

import numpy as np


def distill_posterior(
    samples: np.ndarray,
    log_prob: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress a 20,000-draw MCMC chain into M = 50 weighted super-particles.

    Args:
        samples: Posterior draws of shape ``(N, D)``.
        log_prob: Optional log-density values of shape ``(N,)``.

    Returns:
        ``(particles, weights)`` where ``particles`` has shape ``(50, D)`` and
        ``weights`` has shape ``(50,)`` summing to 1.0.
    """
    del log_prob
    arr = np.asarray(samples, dtype=np.float64)
    n_draws = arr.shape[0]
    m_particles = 50
    step = max(1, n_draws // m_particles)
    idx = np.arange(0, n_draws, step)[:m_particles]
    particles = arr[idx].copy()
    weights = np.full(m_particles, 1.0 / m_particles, dtype=np.float64)
    return particles, weights
