"""[MUTABLE] Branchless vectorized constrained MCMC kernel for 16_branchless_nested.

Baseline: Fixed-step vectorized random-walk Metropolis-Hastings inside the
hard likelihood contour L(theta) > L_star.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnums=(2, 3, 6))
def evolve_particles(
    particles: jax.Array,
    log_lik_vals: jax.Array,
    log_prior_fn: Callable[[jax.Array], jax.Array],
    log_lik_fn: Callable[[jax.Array], jax.Array],
    log_l_star: jax.Array,
    step_scale: jax.Array,
    n_steps: int,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Evolve ``N_live`` particles simultaneously inside ``L(theta) > L_star``.

    Must be branchless and vectorized (no variable-length Python ``while`` loops).
    Returns ``(new_particles, new_log_lik_vals)``.
    """
    n_live, dim = particles.shape
    log_priors = log_prior_fn(particles)

    def step_fn(carry, key):
        p, lp, ll = carry
        k_prop, k_acc = jax.random.split(key)
        prop = p + step_scale * jax.random.normal(k_prop, (n_live, dim), dtype=jnp.float64)
        prop_lp = log_prior_fn(prop)
        prop_ll = log_lik_fn(prop)

        inside = prop_ll > log_l_star
        log_alpha = prop_lp - lp
        u = jnp.log(jax.random.uniform(k_acc, (n_live,), dtype=jnp.float64))
        accept = inside & (u < log_alpha) & jnp.isfinite(prop_ll) & jnp.isfinite(prop_lp)

        p_next = jnp.where(accept[:, None], prop, p)
        lp_next = jnp.where(accept, prop_lp, lp)
        ll_next = jnp.where(accept, prop_ll, ll)
        return (p_next, lp_next, ll_next), None

    keys = jax.random.split(rng_key, n_steps)
    (p_out, _, ll_out), _ = jax.lax.scan(step_fn, (particles, log_priors, log_lik_vals), keys)
    return p_out, ll_out
