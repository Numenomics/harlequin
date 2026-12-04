"""Baseline Fractional / Levy MCMC solver (Project 42).

Literature baseline: Standard Gaussian-proposal MALA on heavy-tailed
(student_t_10d) and multimodal (gmm_4mode_10d) targets.
"""

from __future__ import annotations

import numpy as np


def _mala_step(
    target,
    x: np.ndarray,
    lp: float,
    grad: np.ndarray,
    step_size: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray]:
    h2 = step_size ** 2
    mean_fwd = x + 0.5 * h2 * grad
    prop = mean_fwd + step_size * rng.normal(size=x.shape)
    lp_prop, grad_prop = target.log_prob_and_grad(prop)

    mean_rev = prop + 0.5 * h2 * grad_prop
    log_q_fwd = -0.5 * float(np.sum((prop - mean_fwd) ** 2)) / h2
    log_q_rev = -0.5 * float(np.sum((x - mean_rev) ** 2)) / h2

    log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)
    if np.log(rng.uniform()) < log_alpha:
        return prop, lp_prop, grad_prop
    return x, lp, grad


def run_levy_sampler(
    target,
    n_chains: int = 4,
    n_samples: int = 500,
    seed: int = 0,
    n_burnin: int = 100,
    step_size: float = 0.45,
) -> np.ndarray:
    """Run standard Gaussian-proposal MALA returning chains of shape (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        x = rng.normal(0.0, 1.5, size=dim)
        lp, grad = target.log_prob_and_grad(x)
        for t in range(n_burnin + n_samples):
            x, lp, grad = _mala_step(target, x, lp, grad, step_size, rng)
            if t >= n_burnin:
                chains[c, t - n_burnin] = x

    return chains
