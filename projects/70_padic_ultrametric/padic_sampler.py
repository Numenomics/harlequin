"""Baseline solver for Project 70: p-adic Ultrametric Sampler (T2, MCMC Stream).

Baseline: Multi-chain HMC interleaved with isotropic Gaussian mode-jump
proposals on rugged hierarchical 4-mode / 8-mode mixtures.
"""

from __future__ import annotations

import numpy as np


def sample_padic_ultrametric(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 400,
    n_leapfrog: int = 4,
    eps: float = 0.14,
    p_jump: float = 0.25,
    jump_scale: float = 2.0,
) -> np.ndarray:
    """Run multi-chain HMC with isotropic Gaussian mode-jump proposals -> (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    chains = np.zeros((n_chains, n_steps, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 1.5, size=(dim,))
        lp = float(target.log_prob(q))
        for t in range(n_steps):
            if rng.uniform() < p_jump:
                # Symmetric isotropic Gaussian mode-jump proposal
                q_prop = q + jump_scale * rng.normal(size=(dim,))
                lp_prop = float(target.log_prob(q_prop))
                if np.isfinite(lp_prop) and np.log(rng.uniform()) < (lp_prop - lp):
                    q, lp = q_prop, lp_prop
            else:
                # Standard leapfrog HMC step
                p = rng.normal(size=(dim,))
                k_cur = 0.5 * float(np.sum(p * p))
                q_new = q.copy()
                p_new = p.copy()
                _, g = target.value_and_grad(q_new)
                p_new = p_new + 0.5 * eps * g
                for step in range(n_leapfrog):
                    q_new = q_new + eps * p_new
                    lp_new, g = target.value_and_grad(q_new)
                    if step < n_leapfrog - 1:
                        p_new = p_new + eps * g
                p_new = p_new + 0.5 * eps * g
                k_new = 0.5 * float(np.sum(p_new * p_new))
                log_alpha = (lp_new - k_new) - (lp - k_cur)
                if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                    q, lp = q_new, float(lp_new)
            chains[c, t] = q

    return chains
