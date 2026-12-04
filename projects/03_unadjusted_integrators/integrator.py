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
    n_steps: int = 499,
    burn_in: int = 120,
) -> np.ndarray:
    """Run diagonally-preconditioned BAOAB (underdamped Langevin) under <= 2,000 grad evals.

    BAOAB splitting with one gradient evaluation per step (+ one initial):
      B: half kick, A: half drift, O: partial momentum refresh, A: half drift, B: half kick.
    A mild diagonal preconditioner (inverse mass) is adapted from running gradient
    RMS during burn-in, then frozen for sampling.
    """
    rng = np.random.default_rng(seed)
    dt = 0.011 * float(step_size_scale)
    gamma = 1.4
    eta = float(np.exp(-gamma * dt))
    noise_coeff = float(np.sqrt(max(1.0 - eta * eta, 0.0)))

    x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_chains, dim)), dtype=jnp.float64)
    v = jnp.zeros((n_chains, dim), dtype=jnp.float64)
    grad_fn = jax.jit(jax.vmap(metered_target.grad_log_prob))

    # Mild diagonal inverse mass, adapted during burn-in then frozen.
    m_inv = jnp.ones((dim,), dtype=jnp.float64)
    g2_ema = jnp.ones((dim,), dtype=jnp.float64)
    ema_decay = 0.97
    adapt_steps = min(burn_in, 100)

    draws = np.empty((n_chains, n_steps - burn_in, dim), dtype=np.float64)

    g = grad_fn(x)
    g = jnp.clip(g, -100.0, 100.0)

    for t in range(n_steps):
        # B (half kick)
        v = v + (0.5 * dt) * (m_inv[None, :] * g)
        # A (half drift)
        x = x + (0.5 * dt) * v
        # O (thermostat / partial momentum refresh, non-reversible)
        noise = jnp.asarray(rng.normal(size=(n_chains, dim)), dtype=jnp.float64)
        v = eta * v + noise_coeff * jnp.sqrt(m_inv[None, :]) * noise
        # A (half drift)
        x = x + (0.5 * dt) * v
        # B (half kick)
        g = grad_fn(x)
        g = jnp.clip(g, -100.0, 100.0)
        v = v + (0.5 * dt) * (m_inv[None, :] * g)

        # Adapt diagonal preconditioner from gradient RMS during burn-in.
        if t < adapt_steps:
            g2 = jnp.mean(g * g, axis=0)
            g2_ema = ema_decay * g2_ema + (1.0 - ema_decay) * (g2 + 1e-8)
            m_inv_raw = 1.0 / jnp.sqrt(g2_ema + 1e-2)
            m_inv_raw = m_inv_raw / jnp.mean(m_inv_raw)
            # Blend toward identity for stability across targets/scales.
            m_inv = 0.7 * jnp.ones_like(m_inv_raw) + 0.3 * m_inv_raw
            m_inv = jnp.clip(m_inv, 0.5, 2.0)

        if t >= burn_in:
            draws[:, t - burn_in, :] = np.asarray(x, dtype=np.float64)

    return draws
