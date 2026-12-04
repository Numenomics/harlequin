"""Baseline Speculative MCMC solver (Project 32).

Literature baseline: Serial MALA (block_size K = 1) using 1 target evaluation
per batch, paired with the cheap surrogate draft interface.
"""

from __future__ import annotations

import numpy as np


def run_speculative_mcmc(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 450,
    burn_in: int = 150,
    step_size: float = 0.42,
) -> tuple[np.ndarray, int]:
    """Serial MALA (K=1 per batch) across n_chains vectorized per batch."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 1.0, size=(n_chains, dim))
    lp, grad = target.log_prob_and_grad_batch(q)
    n_keep = n_steps - burn_in
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)
    accepted_transitions = 0

    for step in range(n_steps):
        noise = rng.normal(size=(n_chains, dim))
        q_prop = q + 0.5 * (step_size ** 2) * grad + step_size * noise
        lp_p, grad_p = target.log_prob_and_grad_batch(q_prop)

        fwd = -0.5 / (step_size ** 2) * np.sum((q_prop - q - 0.5 * (step_size ** 2) * grad) ** 2, axis=-1)
        bwd = -0.5 / (step_size ** 2) * np.sum((q - q_prop - 0.5 * (step_size ** 2) * grad_p) ** 2, axis=-1)
        log_alpha = (lp_p + bwd) - (lp + fwd)
        acc = np.log(rng.uniform(size=n_chains)) < log_alpha

        q[acc] = q_prop[acc]
        lp[acc] = lp_p[acc]
        grad[acc] = grad_p[acc]
        accepted_transitions += int(np.sum(acc))

        if step >= burn_in:
            chains[:, step - burn_in, :] = q

    return chains, accepted_transitions
