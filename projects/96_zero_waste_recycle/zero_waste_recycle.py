"""[MUTABLE] Baseline post-warmup HMC estimator for 96_zero_waste_recycle.

Discards all warmup draws and rejected proposals, returning post_draws
with uniform normalized weights.
"""

from __future__ import annotations

import numpy as np


def recycle_trace(
    warmup_draws: np.ndarray,
    post_draws: np.ndarray,
    proposed_draws: np.ndarray,
    accept_probs: np.ndarray,
    log_p_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Standard post-warmup estimator discarding warmup and rejected proposals."""
    del warmup_draws, proposed_draws, accept_probs, log_p_vals
    n_chains, n_samples, dim = post_draws.shape
    particles = post_draws.reshape(n_chains * n_samples, dim)
    weights = np.full(particles.shape[0], 1.0 / particles.shape[0], dtype=np.float64)
    return particles, weights
