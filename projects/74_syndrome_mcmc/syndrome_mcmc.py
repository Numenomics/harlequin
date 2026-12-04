"""Baseline solver for Project 74: Syndrome MCMC (T2, MCMC Stream).

Baseline: Single-site Gibbs-with-Gradients (GWG) on correlated binary /
parity-constrained Ising & spike-and-slab models.
"""

from __future__ import annotations

import numpy as np


def _gwg_probs(x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    logits = 0.5 * grad * (1.0 - 2.0 * x)
    logits = logits - np.max(logits)
    p = np.exp(logits)
    return p / np.sum(p)


def sample_syndrome_mcmc(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 800,
) -> np.ndarray:
    """Run single-site Gibbs-with-Gradients (GWG) on {0, 1}^D -> chains (C, N, D)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    chains = np.zeros((n_chains, n_steps, dim), dtype=np.float64)

    for c in range(n_chains):
        x = rng.integers(0, 2, size=(dim,)).astype(np.float64)
        lp, grad = target.value_and_grad(x)
        for t in range(n_steps):
            q_fwd = _gwg_probs(x, grad)
            site = int(rng.choice(dim, p=q_fwd))
            x_prop = x.copy()
            x_prop[site] = 1.0 - x_prop[site]

            lp_prop, grad_prop = target.value_and_grad(x_prop)
            q_rev = _gwg_probs(x_prop, grad_prop)

            log_alpha = (lp_prop - lp) + np.log(max(float(q_rev[site]), 1e-30)) - np.log(max(float(q_fwd[site]), 1e-30))
            if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                x, lp, grad = x_prop, lp_prop, grad_prop
            chains[c, t] = x

    return chains
