"""[MUTABLE] Spatial Tracing-JIT Samplers with Reversible Deoptimization (baseline: small-step HMC)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

STEP_SIZE = 0.03
N_LEAPFROG = 16


def run_chains(
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Global fixed small-step HMC baseline.

    Returns an array of shape ``(n_chains, n_samples, dim)``.
    """
    step_size = STEP_SIZE
    n_leapfrog = N_LEAPFROG
    total_steps = n_warmup + n_samples

    def one_chain(key: jax.Array, q0: jax.Array) -> jax.Array:
        lp0, g0 = counted_target.value_and_grad(q0)

        def leapfrog(q, p, lp, g):
            def body(_, state):
                qs, ps, gs, lps = state
                ph = ps + 0.5 * step_size * gs
                qn = qs + step_size * ph
                lpn, gn = counted_target.value_and_grad(qn)
                pn = ph + 0.5 * step_size * gn
                return qn, pn, gn, lpn

            return jax.lax.fori_loop(0, n_leapfrog, body, (q, p, g, lp))

        def step_fn(carry, k):
            q, lp, g = carry
            k_mom, k_acc = jax.random.split(k)
            p0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum(p0**2)

            qp, pp, gp, lpp = leapfrog(q, p0, lp, g)
            hp = -lpp + 0.5 * jnp.sum(pp**2)

            log_acc = h0 - hp
            valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(qp))
            accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)

            qn = jnp.where(accept, qp, q)
            lpn = jnp.where(accept, lpp, lp)
            gn = jnp.where(accept, gp, g)
            return (qn, lpn, gn), qn

        keys = jax.random.split(key, total_steps)
        _, traj = jax.lax.scan(step_fn, (q0, lp0, g0), keys)
        return traj[n_warmup:]

    run_all = jax.jit(jax.vmap(one_chain))
    master_key = jax.random.PRNGKey(seed)
    k_init, k_chains = jax.random.split(master_key)
    q_init = 0.2 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)

    return np.asarray(run_all(chain_keys, q_init), dtype=np.float64)
