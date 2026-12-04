"""Baseline solver for Project 72: LLL Lattice Sampler (T2, MCMC Stream).

Baseline: Standard Euclidean HMC on periodic / skewed-lattice multimodal
posteriors (evaluated on wrapped periodic observables).
"""

from __future__ import annotations

import numpy as np


def sample_lll_lattice(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 400,
    n_leapfrog: int = 4,
    eps: float = 0.12,
) -> np.ndarray:
    """Run standard Euclidean HMC in x-space and return chains (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    chains = np.zeros((n_chains, n_steps, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 0.8, size=(dim,))
        lp, _ = target.value_and_grad(q)
        for t in range(n_steps):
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
