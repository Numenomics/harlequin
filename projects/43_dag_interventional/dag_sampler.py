"""Baseline DAG Interventional MCMC solver (Project 43).

Literature baseline: Structure-blind HMC ignoring DAG adjacency `target.adj`.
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


def run_dag_sampler(
    target,
    n_chains: int = 4,
    n_samples: int = 500,
    seed: int = 0,
    n_burnin: int = 100,
    step_size: float = 0.25,
    n_leapfrog: int = 6,
) -> np.ndarray:
    """Run structure-blind HMC returning chains of shape (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 1.0, size=dim)
        lp, grad = target.log_prob_and_grad(q)
        for t in range(n_burnin + n_samples):
            q, lp, grad = _hmc_step(target, q, lp, grad, step_size, n_leapfrog, rng)
            if t >= n_burnin:
                chains[c, t - n_burnin] = q

    return chains
