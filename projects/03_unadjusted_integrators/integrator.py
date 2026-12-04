"""Mutable solver for 03_unadjusted_integrators: Unadjusted Langevin & Splitting Integrators."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget


def run_integrator(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    step_size_scale: float = 1.0,
    n_chains: int = 4,
    n_steps: int = 400,
    burn_in: int = 100,
) -> np.ndarray:
    """Run Unadjusted Langevin Algorithm (ULA) under <= 2,000 gradient evaluations."""
    rng = np.random.default_rng(seed)
    base_dt = 0.005 * float(step_size_scale)
    sqrt_2dt = np.sqrt(2.0 * base_dt)

    x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_chains, dim)), dtype=jnp.float64)
    grad_fn = jax.jit(jax.vmap(metered_target.grad_log_prob))

    draws = np.empty((n_chains, n_steps - burn_in, dim), dtype=np.float64)
    for t in range(n_steps):
        g = grad_fn(x)
        g = jnp.clip(g, -50.0, 50.0)
        noise = jnp.asarray(rng.normal(size=(n_chains, dim)), dtype=jnp.float64)
        x = x + base_dt * g + sqrt_2dt * noise
        if t >= burn_in:
            draws[:, t - burn_in, :] = np.asarray(x, dtype=np.float64)

    return draws
