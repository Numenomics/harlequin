"""Mutable solver for 07_surrogate_da_mcmc: Zero-Autodiff Surrogate & Delayed-Acceptance MCMC."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def run_surrogate_mcmc(
    oracle,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 1100,
    burn_in: int = 200,
) -> np.ndarray:
    """Adaptive Random-Walk Metropolis using ZERO autodiff (<= 5,000 oracle calls)."""
    rng = np.random.default_rng(seed)
    lp_vmap = jax.jit(jax.vmap(oracle.log_prob))

    x = rng.normal(0.0, 0.5, size=(n_chains, dim))
    lp = np.array(lp_vmap(jnp.asarray(x, dtype=jnp.float64)), dtype=np.float64, copy=True)

    log_scale = np.full(n_chains, np.log(2.38 / np.sqrt(dim)), dtype=np.float64)
    draws = np.empty((n_chains, n_steps - burn_in, dim), dtype=np.float64)

    for t in range(n_steps):
        scales = np.exp(log_scale)[:, None]
        prop = x + scales * rng.normal(size=(n_chains, dim))
        lp_prop = np.array(lp_vmap(jnp.asarray(prop, dtype=jnp.float64)), dtype=np.float64, copy=True)

        log_alpha = lp_prop - lp
        u = np.log(rng.uniform(size=n_chains))
        acc = np.isfinite(log_alpha) & (u < log_alpha)

        x[acc] = prop[acc]
        lp[acc] = lp_prop[acc]

        # Robbins-Monro step-size adaptation during burn-in
        if t < burn_in:
            alpha_prob = np.minimum(1.0, np.exp(np.clip(log_alpha, -50.0, 0.0)))
            gamma = 1.0 / (t + 10.0) ** 0.6
            log_scale = np.clip(log_scale + gamma * (alpha_prob - 0.234), -6.0, 2.0)
        else:
            draws[:, t - burn_in, :] = x

    return draws
