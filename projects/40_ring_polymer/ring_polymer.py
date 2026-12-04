"""Baseline Ring-Polymer MCMC solver (Project 40).

Literature baseline: Classical HMC (P = 1 bead) with dispersed initialization
on separated double-well / multimodal targets.
"""

from __future__ import annotations

import numpy as np


def _hmc_step(
    target,
    q: np.ndarray,
    lp: float,
    grad: np.ndarray,
    step_size: float,
    n_leapfrog: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray]:
    p0 = rng.normal(size=q.shape)
    q_new = q.copy()
    p_new = p0 + 0.5 * step_size * grad
    for i in range(n_leapfrog):
        q_new = q_new + step_size * p_new
        lp_new, grad_new = target.log_prob_and_grad(q_new)
        if i != n_leapfrog - 1:
            p_new = p_new + step_size * grad_new
    p_new = p_new + 0.5 * step_size * grad_new

    cur_h = -lp + 0.5 * float(np.sum(p0 ** 2))
    prop_h = -lp_new + 0.5 * float(np.sum(p_new ** 2))
    if np.log(rng.uniform()) < (cur_h - prop_h):
        return q_new, lp_new, grad_new
    return q, lp, grad


def run_ring_polymer_mcmc(
    target,
    n_chains: int = 8,
    n_samples: int = 200,
    seed: int = 0,
    n_burnin: int = 50,
    step_size: float = 0.22,
    n_leapfrog: int = 6,
) -> np.ndarray:
    """Run classical HMC (P = 1 bead) returning chains of shape (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 2.0, size=dim)
        lp, grad = target.log_prob_and_grad(q)
        for t in range(n_burnin + n_samples):
            q, lp, grad = _hmc_step(target, q, lp, grad, step_size, n_leapfrog, rng)
            if t >= n_burnin:
                chains[c, t - n_burnin] = q

    return chains
