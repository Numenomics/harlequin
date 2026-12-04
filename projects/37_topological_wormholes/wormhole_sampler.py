"""Baseline Topological Wormholes solver (Project 37).

Literature baseline: Standard HMC + random-walk MH mixture on separated
multimodal targets (gmm_4mode_10d, gmm_8mode_20d).
"""

from __future__ import annotations

import numpy as np


def run_wormhole_sampler(
    target,
    dim: int,
    seed: int = 0,
    n_chains: int = 8,
    n_steps: int = 400,
    burn_in: int = 120,
    hmc_eps: float = 0.18,
    n_leapfrog: int = 5,
    rw_scale: float = 2.8,
) -> np.ndarray:
    """Mixture of HMC steps and large-step random-walk MH moves."""
    rng = np.random.default_rng(seed)
    n_keep = n_steps - burn_in
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 3.0, size=dim)
        lp, grad = target.log_prob_and_grad(q)
        for step in range(n_steps):
            if step % 3 == 0:
                # Large-step random-walk MH attempt for mode hopping
                q_prop = q.copy()
                q_prop[:3] += rng.normal(0.0, rw_scale, size=min(3, dim))
                lp_new, grad_new = target.log_prob_and_grad(q_prop)
                if np.log(rng.uniform()) < (lp_new - lp):
                    q, lp, grad = q_prop, lp_new, grad_new
            else:
                # Standard HMC step
                p = rng.normal(size=dim)
                q_new = q.copy()
                p_new = p + 0.5 * hmc_eps * grad
                for lf in range(n_leapfrog):
                    q_new = q_new + hmc_eps * p_new
                    lp_new, grad_new = target.log_prob_and_grad(q_new)
                    if lf < n_leapfrog - 1:
                        p_new = p_new + hmc_eps * grad_new
                p_new = p_new + 0.5 * hmc_eps * grad_new
                log_alpha = (lp_new - 0.5 * np.sum(p_new ** 2)) - (lp - 0.5 * np.sum(p ** 2))
                if np.log(rng.uniform()) < log_alpha:
                    q, lp, grad = q_new, lp_new, grad_new

            if step >= burn_in:
                chains[c, step - burn_in] = q

    return chains
