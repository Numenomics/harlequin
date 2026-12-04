"""Baseline Parareal / Parallel-in-Time MCMC: Exact serial MALA execution.

Executes a 500-step MALA chain using pre-drawn noise (z_noise, u_accept) so the
trajectory matches the reference serial chain identically (max_diff == 0.0).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def run_parareal_mala(
    val_and_grad_fn,
    x0: np.ndarray,
    z_noise: np.ndarray,
    u_accept: np.ndarray,
    step_size: float = 0.05,
) -> np.ndarray:
    """Run MALA over T steps driven by fixed noise (z_noise, u_accept).

    Args:
        val_and_grad_fn: Callable returning ``(log_prob, grad_log_prob)``.
        x0: Initial state ``(dim,)``.
        z_noise: Standard normal proposal noise ``(T, dim)``.
        u_accept: Uniform [0, 1) acceptance thresholds ``(T,)``.
        step_size: MALA step size ``eps``.

    Returns:
        chain: Trajectory array of shape ``(T, dim)``.
    """
    eps = float(step_size)
    half_eps2 = 0.5 * eps * eps
    inv_2eps2 = 1.0 / (2.0 * eps * eps)

    x0_j = jnp.asarray(x0, dtype=jnp.float64)
    z_j = jnp.asarray(z_noise, dtype=jnp.float64)
    u_j = jnp.asarray(u_accept, dtype=jnp.float64)

    lp0, g0 = val_and_grad_fn(x0_j)

    def _step(carry, inputs):
        x, lp, g = carry
        z, u = inputs

        mean_fwd = x + half_eps2 * g
        x_prop = mean_fwd + eps * z
        lp_prop, g_prop = val_and_grad_fn(x_prop)
        mean_rev = x_prop + half_eps2 * g_prop

        log_q_fwd = -inv_2eps2 * jnp.sum((x_prop - mean_fwd) ** 2)
        log_q_rev = -inv_2eps2 * jnp.sum((x - mean_rev) ** 2)
        log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)

        accept = jnp.log(u) < log_alpha
        x_next = jnp.where(accept, x_prop, x)
        lp_next = jnp.where(accept, lp_prop, lp)
        g_next = jnp.where(accept, g_prop, g)
        return (x_next, lp_next, g_next), x_next

    _, chain = jax.lax.scan(_step, (x0_j, lp0, g0), (z_j, u_j))
    return np.asarray(chain, dtype=np.float64)
