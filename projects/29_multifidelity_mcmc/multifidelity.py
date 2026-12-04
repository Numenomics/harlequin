"""Baseline Multifidelity MCMC solver (Project 29).

Literature baseline: Single-level MALA/HMC on the fine-grid solver (level=2,
cost=100 per eval), strictly respecting <= 10,000 coarse-equivalent units.
"""

from __future__ import annotations

import numpy as np


def run_multifidelity_mcmc(
    target,
    dim: int,
    seed: int = 0,
    n_steps: int = 90,
    burn_in: int = 20,
    step_size: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Single-level fine-grid MALA baseline (90 fine evals = 9,000 coarse units)."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 0.5, size=dim)
    lp, grad = target.log_prob_and_grad(q, level=2)
    samples = []

    for step in range(n_steps - 1):
        noise = rng.normal(size=dim)
        q_prop = q + 0.5 * (step_size ** 2) * grad + step_size * noise
        lp_p, grad_p = target.log_prob_and_grad(q_prop, level=2)

        fwd = -0.5 / (step_size ** 2) * float(np.sum((q_prop - q - 0.5 * (step_size ** 2) * grad) ** 2))
        bwd = -0.5 / (step_size ** 2) * float(np.sum((q - q_prop - 0.5 * (step_size ** 2) * grad_p) ** 2))
        if np.log(rng.uniform()) < (lp_p + bwd) - (lp + fwd):
            q, lp, grad = q_prop, lp_p, grad_p
        if step >= burn_in:
            samples.append(q.copy())

    particles = np.asarray(samples, dtype=np.float64)
    log_weights = np.full(particles.shape[0], -np.log(particles.shape[0]), dtype=np.float64)
    return particles, log_weights, 0.0
