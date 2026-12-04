"""Baseline solver for Project 87: Discrete Energy Flow Matching (T2, Weighted Particles).

Baseline: Discrete Annealed Importance Sampling (AIS) with Gibbs-With-Gradient
(GWG) transition kernels from uniform Bernoulli(0.5) to the target Ising model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp


def run_discrete_energy_fm(
    target: Any,
    dim: int,
    seed: int = 0,
    n_particles: int = 64,
    n_temps: int = 25,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Discrete AIS with GWG kernels and return (particles, log_w, log_z_hat)."""
    rng = np.random.default_rng(seed)
    betas = np.linspace(0.0, 1.0, n_temps + 1)

    # Start from uniform Bernoulli(0.5)^D with exact log Z_0 = D * log(2)
    x = rng.integers(0, 2, size=(n_particles, dim)).astype(np.float64)
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z_0 = dim * np.log(2.0)

    for t in range(1, n_temps + 1):
        b_prev, b_curr = float(betas[t - 1]), float(betas[t])
        lp_curr, grad_curr = target.value_and_grad_batch(x)
        log_w += (b_curr - b_prev) * lp_curr

        # Single-site GWG proposal at temperature b_curr
        # Score delta for flipping bit j: (1 - 2*x_j) * b_curr * grad_j
        logits_fwd = 0.5 * b_curr * (1.0 - 2.0 * x) * grad_curr
        logits_fwd -= logsumexp(logits_fwd, axis=-1, keepdims=True)
        probs_fwd = np.exp(logits_fwd)

        # Sample coordinate j to flip
        u = rng.uniform(size=n_particles)
        cdf = np.cumsum(probs_fwd, axis=-1)
        j_idx = np.sum(cdf < u[:, None], axis=-1)
        j_idx = np.clip(j_idx, 0, dim - 1)

        prop = x.copy()
        prop[np.arange(n_particles), j_idx] = 1.0 - prop[np.arange(n_particles), j_idx]
        lp_prop, grad_prop = target.value_and_grad_batch(prop)

        logits_rev = 0.5 * b_curr * (1.0 - 2.0 * prop) * grad_prop
        logits_rev -= logsumexp(logits_rev, axis=-1, keepdims=True)

        log_q_fwd = logits_fwd[np.arange(n_particles), j_idx]
        log_q_rev = logits_rev[np.arange(n_particles), j_idx]
        log_alpha = b_curr * (lp_prop - lp_curr) + (log_q_rev - log_q_fwd)

        accept = np.log(rng.uniform(size=n_particles)) < np.minimum(0.0, log_alpha)
        x = np.where(accept[:, None], prop, x)

    log_z_hat = float(log_z_0 + logsumexp(log_w) - np.log(n_particles))
    return x, log_w, log_z_hat
