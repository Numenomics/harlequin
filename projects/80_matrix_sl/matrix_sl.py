"""[MUTABLE] Matrix-Controlled Stochastic Localization (baseline: isotropic AIS with MALA)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from shared.gates import CountedTarget

PRIOR_STD = 3.0
N_TEMPS = 24
STEP_SIZE = 0.22


def sample_and_weight(
    counted_target: CountedTarget,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run isotropic AIS with exact MH-corrected MALA transitions.

    Returns ``(particles, log_weights, log_z_hat)``.
    """
    betas = jnp.linspace(0.0, 1.0, N_TEMPS + 1, dtype=jnp.float64)
    prior_var = PRIOR_STD**2
    log_prior_norm = -0.5 * dim * jnp.log(2.0 * jnp.pi * prior_var)

    def prior_lp_and_grad(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        lp = -0.5 * jnp.sum(x**2) / prior_var + log_prior_norm
        g = -x / prior_var
        return lp, g

    def one_particle(key: jax.Array) -> tuple[jax.Array, jax.Array]:
        k_init, k_steps = jax.random.split(key)
        x0 = PRIOR_STD * jax.random.normal(k_init, (dim,), dtype=jnp.float64)
        lp_p0, g_p0 = prior_lp_and_grad(x0)
        lp_t0, g_t0 = counted_target.value_and_grad(x0)

        def step_fn(carry, inputs):
            x, lp_p, g_p, lp_t, g_t, log_w = carry
            beta_prev, beta_curr, k = inputs
            log_w_next = log_w + (beta_curr - beta_prev) * (lp_t - lp_p)

            # Adaptive step size shrinks slightly as beta -> 1
            eps = STEP_SIZE * (1.0 - 0.5 * beta_curr)
            lp_b = (1.0 - beta_curr) * lp_p + beta_curr * lp_t
            g_b = (1.0 - beta_curr) * g_p + beta_curr * g_t

            k_prop, k_acc = jax.random.split(k)
            noise = jax.random.normal(k_prop, (dim,), dtype=jnp.float64)
            mean_fwd = x + 0.5 * (eps**2) * g_b
            x_prop = mean_fwd + eps * noise

            lp_p_prop, g_p_prop = prior_lp_and_grad(x_prop)
            lp_t_prop, g_t_prop = counted_target.value_and_grad(x_prop)
            lp_b_prop = (1.0 - beta_curr) * lp_p_prop + beta_curr * lp_t_prop
            g_b_prop = (1.0 - beta_curr) * g_p_prop + beta_curr * g_t_prop

            mean_rev = x_prop + 0.5 * (eps**2) * g_b_prop
            log_q_fwd = -0.5 * jnp.sum((x_prop - mean_fwd) ** 2) / (eps**2)
            log_q_rev = -0.5 * jnp.sum((x - mean_rev) ** 2) / (eps**2)

            log_acc = (lp_b_prop - lp_b) + (log_q_rev - log_q_fwd)
            valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(x_prop))
            accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)

            x_next = jnp.where(accept, x_prop, x)
            lp_p_next = jnp.where(accept, lp_p_prop, lp_p)
            g_p_next = jnp.where(accept, g_p_prop, g_p)
            lp_t_next = jnp.where(accept, lp_t_prop, lp_t)
            g_t_next = jnp.where(accept, g_t_prop, g_t)
            return (x_next, lp_p_next, g_p_next, lp_t_next, g_t_next, log_w_next), None

        step_keys = jax.random.split(k_steps, N_TEMPS)
        init_carry = (x0, lp_p0, g_p0, lp_t0, g_t0, jnp.float64(0.0))
        end_carry, _ = jax.lax.scan(step_fn, init_carry, (betas[:-1], betas[1:], step_keys))
        return end_carry[0], end_carry[5]

    run_all = jax.jit(jax.vmap(one_particle))
    keys = jax.random.split(jax.random.PRNGKey(seed), n_particles)
    particles, log_w = run_all(keys)
    particles_np = np.asarray(particles, dtype=np.float64)
    log_w_np = np.asarray(log_w, dtype=np.float64)
    log_z_hat = float(logsumexp(log_w_np) - np.log(n_particles))
    return particles_np, log_w_np, log_z_hat
