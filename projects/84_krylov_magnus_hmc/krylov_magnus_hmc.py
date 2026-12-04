"""[MUTABLE] Krylov-Magnus Exponential Symplectic HMC (baseline: diagonal-adapted leapfrog HMC)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

INIT_STEP_SIZE = 0.08
N_LEAPFROG = 8
TARGET_ACCEPT = 0.70


def run_chains(
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 250,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Run leapfrog HMC with warmup diagonal mass-matrix & dual-averaging adaptation.

    Returns an array of shape ``(n_chains, n_samples, dim)``.
    """
    n_leapfrog = N_LEAPFROG

    def one_chain(key: jax.Array, q0: jax.Array) -> jax.Array:
        lp0, g0 = counted_target.value_and_grad(q0)

        def leapfrog(q, p, lp, g, eps, inv_mass_sqrt):
            def body(_, state):
                q_s, p_s, g_s, lp_s = state
                p_half = p_s + 0.5 * eps * g_s
                q_next = q_s + eps * (inv_mass_sqrt * inv_mass_sqrt * p_half)
                lp_next, g_next = counted_target.value_and_grad(q_next)
                p_next = p_half + 0.5 * eps * g_next
                return q_next, p_next, g_next, lp_next

            return jax.lax.fori_loop(0, n_leapfrog, body, (q, p, g, lp))

        def warmup_step(carry, k):
            q, lp, g, eps, log_eps_avg, h_bar, step_idx, mean_q, m2_q, inv_mass_sqrt = carry
            k_mom, k_acc = jax.random.split(k)
            mass_sqrt = 1.0 / inv_mass_sqrt
            p0 = mass_sqrt * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum((inv_mass_sqrt * p0) ** 2)

            q_prop, p_prop, g_prop, lp_prop = leapfrog(q, p0, lp, g, eps, inv_mass_sqrt)
            h_prop = -lp_prop + 0.5 * jnp.sum((inv_mass_sqrt * p_prop) ** 2)

            log_acc = h0 - h_prop
            valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(q_prop))
            acc_prob = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.clip(log_acc, -30.0, 0.0))), 0.0)
            accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)

            q_next = jnp.where(accept, q_prop, q)
            lp_next = jnp.where(accept, lp_prop, lp)
            g_next = jnp.where(accept, g_prop, g)

            # Dual averaging for step size
            t = step_idx + 1.0
            w = 1.0 / (t + 10.0)
            h_bar_next = (1.0 - w) * h_bar + w * (TARGET_ACCEPT - acc_prob)
            log_eps = jnp.log(INIT_STEP_SIZE) - (jnp.sqrt(t) / 0.05) * h_bar_next
            log_eps = jnp.clip(log_eps, jnp.log(1e-4), jnp.log(1.0))
            m_t = t ** (-0.75)
            log_eps_avg_next = m_t * log_eps + (1.0 - m_t) * log_eps_avg
            eps_next = jnp.exp(log_eps)

            # Welford online variance for diagonal mass matrix (active after step 25)
            delta = q_next - mean_q
            mean_q_next = mean_q + delta / t
            m2_q_next = m2_q + delta * (q_next - mean_q_next)
            var_est = jnp.clip(m2_q_next / jnp.maximum(t - 1.0, 1.0), 1e-3, 100.0)
            inv_mass_sqrt_next = jnp.where(t > 25.0, jnp.sqrt(var_est), inv_mass_sqrt)

            return (
                q_next,
                lp_next,
                g_next,
                eps_next,
                log_eps_avg_next,
                h_bar_next,
                t,
                mean_q_next,
                m2_q_next,
                inv_mass_sqrt_next,
            ), None

        warmup_keys = jax.random.split(key, n_warmup + 1)
        k_warm = warmup_keys[:-1]
        k_samp_root = warmup_keys[-1]

        init_carry = (
            q0,
            lp0,
            g0,
            jnp.float64(INIT_STEP_SIZE),
            jnp.float64(jnp.log(INIT_STEP_SIZE)),
            jnp.float64(0.0),
            jnp.float64(0.0),
            jnp.zeros((dim,), dtype=jnp.float64),
            jnp.ones((dim,), dtype=jnp.float64),
            jnp.ones((dim,), dtype=jnp.float64),
        )
        warm_end, _ = jax.lax.scan(warmup_step, init_carry, k_warm)
        q_w, lp_w, g_w, _, log_eps_avg, _, _, _, _, inv_mass_sqrt = warm_end
        fixed_eps = jnp.exp(log_eps_avg)
        mass_sqrt = 1.0 / inv_mass_sqrt

        def sample_step(carry, k):
            q, lp, g = carry
            k_mom, k_acc = jax.random.split(k)
            p0 = mass_sqrt * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            h0 = -lp + 0.5 * jnp.sum((inv_mass_sqrt * p0) ** 2)

            q_prop, p_prop, g_prop, lp_prop = leapfrog(q, p0, lp, g, fixed_eps, inv_mass_sqrt)
            h_prop = -lp_prop + 0.5 * jnp.sum((inv_mass_sqrt * p_prop) ** 2)

            log_acc = h0 - h_prop
            valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(q_prop))
            accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)

            q_next = jnp.where(accept, q_prop, q)
            lp_next = jnp.where(accept, lp_prop, lp)
            g_next = jnp.where(accept, g_prop, g)
            return (q_next, lp_next, g_next), q_next

        samp_keys = jax.random.split(k_samp_root, n_samples)
        _, traj = jax.lax.scan(sample_step, (q_w, lp_w, g_w), samp_keys)
        return traj

    run_all = jax.jit(jax.vmap(one_chain))
    master_key = jax.random.PRNGKey(seed)
    k_init, k_chains = jax.random.split(master_key)
    q_init = 0.25 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)

    return np.asarray(run_all(chain_keys, q_init), dtype=np.float64)
