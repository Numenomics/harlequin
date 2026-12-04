"""Baseline solver for Project 67: Hilbert Collapse (T2, Tractable Density).

Baseline: Standard Sobol QMC importance sampling (zero gradients,
allow_grad=False, <= 10,000 evals) on 4D-10D targets.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, qmc


def fit_hilbert_qmc(
    target,
    seed: int = 0,
    n_samples: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate scrambled Sobol QMC samples from a Gaussian proposal and return (samples, exact_log_q)."""
    dim = target.dim
    scale = 1.6
    # m such that 2^m <= n_samples and <= max_evals
    m = int(np.floor(np.log2(min(n_samples, target.max_evals))))
    n_pts = 2**m
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    u = sampler.random_base2(m=m)
    u = np.clip(u, 1e-6, 1.0 - 1e-6)
    samples = scale * norm.ppf(u)

    log_q = -0.5 * np.sum((samples / scale) ** 2, axis=-1) - dim * np.log(scale * np.sqrt(2.0 * np.pi))
    # Evaluate target log_prob (zero gradients) to verify budget / support downstream IS
    _ = target.log_prob_batch(samples)
    return samples, log_q
