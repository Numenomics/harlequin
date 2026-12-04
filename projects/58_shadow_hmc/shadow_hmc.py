"""[MUTABLE] Shadow-Hamiltonian Compensated HMC (baseline: fixed-step velocity-Verlet HMC)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def run_chains(
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Run MCMC chains and return array of shape ``(n_chains, n_samples, dim)``.

    Baseline: Standard velocity-Verlet leapfrog HMC at a fixed aggressive step size.
    """
    step_size = 0.06
    n_leapfrog = 8
    total_steps = n_warmup + n_samples

    def leapfrog_step(q, p, lp, grad):
        def body(_, state):
            q_s, p_s, g_s = state
            p_half = p_s + 0.5 * step_size * g_s
            q_next = q_s + step_size * p_half
            _, g_next = counted_target.value_and_grad(q_next)
            p_next = p_half + 0.5 * step_size * g_next
            return (q_next, p_next, g_next)

        q_new, p_new, g_new = jax.lax.fori_loop(0, n_leapfrog, body, (q, p, grad))
        lp_new, _ = counted_target.value_and_grad(q_new)
        return q_new, p_new, lp_new, g_new

    def one_chain(key: jax.Array, q0: jax.Array) -> jax.Array:
        lp0, g0 = counted_target.value_and_grad(q0)

        def step_fn(carry, k):
            q, lp, g = carry
            k_mom, k_acc = jax.random.split(k)
            p0 = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum(p0**2)

            q_prop, p_prop, lp_prop, g_prop = leapfrog_step(q, p0, lp, g)
            h_prop = -lp_prop + 0.5 * jnp.sum(p_prop**2)

            log_acc = h0 - h_prop
            valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(q_prop))
            accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)

            q_next = jnp.where(accept, q_prop, q)
            lp_next = jnp.where(accept, lp_prop, lp)
            g_next = jnp.where(accept, g_prop, g)
            return (q_next, lp_next, g_next), q_next

        keys = jax.random.split(key, total_steps)
        _, traj = jax.lax.scan(step_fn, (q0, lp0, g0), keys)
        return traj[n_warmup:]

    run_all = jax.jit(jax.vmap(one_chain))
    master_key = jax.random.PRNGKey(seed)
    k_init, k_chains = jax.random.split(master_key)
    q_init = 0.25 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)

    chains = run_all(chain_keys, q_init)
    return np.asarray(chains, dtype=np.float64)
