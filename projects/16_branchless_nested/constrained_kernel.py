"""[MUTABLE] Branchless vectorized constrained MCMC kernel for 16_branchless_nested.

Conditional affine-invariant stretch (DE-MC) moves mixed with Cholesky-
preconditioned random-walk steps. Only half of the live particles are moved
at a time using the other half as fixed partners, which preserves detailed
balance (a fully simultaneous stretch move biases the ensemble inwards).
Both proposals are branchless/vectorized and target the prior restricted to
the hard contour L(theta) > L_star, so there is no shrinking bias on log_Z.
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
    """Evolve ``N_live`` particles simultaneously inside ``L(theta) > L_star``."""
    n_live, dim = particles.shape
    lp = log_prior_fn(particles)

    # Live-particle covariance preconditioner (ridge for numerical safety).
    centered = particles - jnp.mean(particles, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(max(n_live - 1, 1))
    cov = cov + (1e-8 + 1e-10 * jnp.trace(cov) / dim) * jnp.eye(dim)
    chol = jnp.linalg.cholesky(cov)
    rw_scale = 2.38 / jnp.sqrt(float(dim))

    idx_a = jnp.arange(0, n_live, 2)
    idx_b = jnp.arange(1, n_live, 2)
    half = idx_a.shape[0]

    def half_update(p, lp_arr, ll_arr, act_idx, comp_idx, key):
        h = act_idx.shape[0]
        k_move, k_part, k_z, k_rw, k_acc = jax.random.split(key, 5)
        pa = p[act_idx]
        comp = p[comp_idx]
        lpa = lp_arr[act_idx]
        lla = ll_arr[act_idx]

        partner = comp[jax.random.randint(k_part, (h,), 0, comp.shape[0])]
        u = jax.random.uniform(k_z, (h,))
        z = (1.0 + u) ** 2 / 2.0  # g(z) ∝ z^{-1/2} on [1/2, 2]
        y_stretch = partner - (partner - pa) * z[:, None]

        noise = jax.random.normal(k_rw, (h, dim))
        y_walk = pa + rw_scale * (noise @ chol.T)

        use_stretch = jax.random.uniform(k_move, (h,)) < 0.5
        y = jnp.where(use_stretch[:, None], y_stretch, y_walk)
        lp_y = log_prior_fn(y)
        ll_y = log_lik_fn(y)
        log_alpha = jnp.where(
            use_stretch,
            (dim - 1.0) * jnp.log(z) + lp_y - lpa,
            lp_y - lpa,
        )
        u_acc = jax.random.uniform(k_acc, (h,))
        accept = (
            (ll_y > log_l_star)
            & jnp.isfinite(ll_y)
            & jnp.isfinite(lp_y)
            & (jnp.log(u_acc) < log_alpha)
        )
        p = p.at[act_idx].set(jnp.where(accept[:, None], y, pa))
        lp_arr = lp_arr.at[act_idx].set(jnp.where(accept, lp_y, lpa))
        ll_arr = ll_arr.at[act_idx].set(jnp.where(accept, ll_y, lla))
        return p, lp_arr, ll_arr

    def body(carry, key):
        p, lp_arr, ll_arr = carry
        k1, k2 = jax.random.split(key)
        # Conditional stretch: move even half with odd half fixed as partners.
        p, lp_arr, ll_arr = half_update(p, lp_arr, ll_arr, idx_a, idx_b, k1)
        # Then move odd half using the freshly updated even half as partners.
        p, lp_arr, ll_arr = half_update(p, lp_arr, ll_arr, idx_b, idx_a, k2)
        return (p, lp_arr, ll_arr), None

    keys = jax.random.split(rng_key, n_steps)
    (p_out, _, ll_out), _ = jax.lax.scan(body, (particles, lp, log_lik_vals), keys)
    return p_out, ll_out
