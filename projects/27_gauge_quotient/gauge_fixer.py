"""Baseline Gauge-Quotient MCMC solver (Project 27).

Literature baseline: Unconstrained HMC on rotation/scale-symmetric bilinear
and matrix-factorization targets.
"""

from __future__ import annotations

import numpy as np


def run_gauge_sampler(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 450,
    burn_in: int = 150,
    step_size: float = 0.05,
    n_leapfrog: int = 6,
) -> np.ndarray:
    """Run unconstrained HMC chains returning (n_chains, n_keep, dim)."""
    rng = np.random.default_rng(seed)
    n_keep = n_steps - burn_in
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 0.8, size=dim)
        lp, grad = target.log_prob_and_grad(q)
        for step in range(n_steps):
            p = rng.normal(0.0, 1.0, size=dim)
            q_new = q.copy()
            p_new = p + 0.5 * step_size * grad
            for lf in range(n_leapfrog):
                q_new = q_new + step_size * p_new
                lp_new, grad_new = target.log_prob_and_grad(q_new)
                if lf < n_leapfrog - 1:
                    p_new = p_new + step_size * grad_new
            p_new = p_new + 0.5 * step_size * grad_new

            log_alpha = (lp_new - 0.5 * np.sum(p_new ** 2)) - (lp - 0.5 * np.sum(p ** 2))
            if np.log(rng.uniform()) < log_alpha:
                q, lp, grad = q_new, lp_new, grad_new
            if step >= burn_in:
                chains[c, step - burn_in] = q
    return chains
