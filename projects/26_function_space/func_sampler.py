"""Baseline Function-Space MCMC: Preconditioned Crank-Nicolson (pCN).

Implements resolution-independent pCN proposals:
    u' = sqrt(1 - beta^2) * u + beta * xi,   xi ~ N(0, C_0)
with Metropolis-Hastings acceptance ratio min(1, exp(Phi(u) - Phi(u'))),
where Phi(u) = -log_likelihood(u).
"""

from __future__ import annotations

import numpy as np


def run_pcn(
    neg_log_lik_fn,
    prior_sample_fn,
    dim: int,
    seed: int = 0,
    n_chains: int = 6,
    n_steps: int = 1600,
    burn_in: int = 200,
    beta: float = 0.35,
) -> np.ndarray:
    """Run pCN chains on a function-space inverse problem of resolution ``dim``.

    Returns:
        chains: Array of shape ``(n_chains, n_steps - burn_in, dim)``.
    """
    rng = np.random.default_rng(seed)
    c1 = float(np.sqrt(1.0 - beta * beta))
    n_kept = n_steps - burn_in
    chains = np.zeros((n_chains, n_kept, dim), dtype=np.float64)

    for c in range(n_chains):
        u = np.asarray(prior_sample_fn(rng), dtype=np.float64)
        phi = float(neg_log_lik_fn(u))

        for t in range(n_steps):
            xi = np.asarray(prior_sample_fn(rng), dtype=np.float64)
            u_prop = c1 * u + beta * xi
            phi_prop = float(neg_log_lik_fn(u_prop))

            if np.log(rng.uniform()) < (phi - phi_prop):
                u = u_prop
                phi = phi_prop

            if t >= burn_in:
                chains[c, t - burn_in] = u

    return chains
