"""[MUTABLE] Hyperbolic / geometric HMC sampler for 41_hyperbolic_geodesic.

Baseline: Standard Euclidean HMC with fixed step size and trajectory length.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from shared.gates import CountedTarget

STEP_SIZE = 0.05
N_LEAPFROG = 15


def run_chain(
    target: CountedTarget,
    dim: int,
    rng_key: jax.Array,
    n_warmup: int,
    n_samples: int,
) -> jax.Array:
    """Run a single HMC chain and return samples of shape ``(n_samples, dim)``."""
    k_init, k_run = jax.random.split(rng_key)
    q0 = 0.2 * jax.random.normal(k_init, (dim,), dtype=jnp.float64)
    step = jnp.asarray(STEP_SIZE, dtype=jnp.float64)

    @jax.jit
    def _hmc_step(
        q: jax.Array,
        lp: jax.Array,
        grad: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        k_mom, k_mh = jax.random.split(key)
        p0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)

        def _leapfrog(i: int, state: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
            q_c, p_c, lp_c, g_c = state
            p_half = p_c + 0.5 * step * g_c
            q_next = q_c + step * p_half
            lp_next, g_next = target.value_and_grad(q_next)
            p_next = p_half + 0.5 * step * g_next
            return (q_next, p_next, lp_next, g_next)

        q_prop, p_prop, lp_prop, g_prop = jax.lax.fori_loop(
            0, N_LEAPFROG, _leapfrog, (q, p0, lp, grad)
        )

        log_alpha = (lp_prop - 0.5 * jnp.sum(p_prop**2)) - (lp - 0.5 * jnp.sum(p0**2))
        log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_alpha

        return (
            jnp.where(accept, q_prop, q),
            jnp.where(accept, lp_prop, lp),
            jnp.where(accept, g_prop, grad),
        )

    @jax.jit
    def _run_all(q_start: jax.Array, key: jax.Array) -> jax.Array:
        lp0, g0 = target.value_and_grad(q_start)
        keys = jax.random.split(key, n_warmup + n_samples)

        def body(carry, k):
            q, lp, g = carry
            q_n, lp_n, g_n = _hmc_step(q, lp, g, k)
            return (q_n, lp_n, g_n), q_n

        _, all_draws = jax.lax.scan(body, (q_start, lp0, g0), keys)
        return all_draws[n_warmup:]

    return _run_all(q0, k_run)
