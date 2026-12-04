"""[MUTABLE] Mixed-precision HMC sampler for 20_mixed_precision_mcmc.

Baseline: Standard exact float64 HMC with dual-averaging step-size adaptation
and diagonal mass-matrix adaptation during warmup.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

N_LEAPFROG = 12


def run_chain(
    target_bundle: Any,
    rng_key: jax.Array,
    n_warmup: int,
    n_samples: int,
) -> jax.Array:
    """Run a single HMC chain and return samples of shape ``(n_samples, dim)``.

    Args:
        target_bundle: ``MixedPrecisionTarget`` exposing ``dim``,
            ``target_fp64``, ``target_bf16``, and ``target_fp8``.
        rng_key: JAX PRNG key.
        n_warmup: Number of warmup iterations.
        n_samples: Number of post-warmup samples to return.
    """
    dim = target_bundle.dim
    fp64 = target_bundle.target_fp64

    k_init, k_run = jax.random.split(rng_key)
    q0 = 0.25 * jax.random.normal(k_init, (dim,), dtype=jnp.float64)

    @jax.jit
    def _hmc_step(
        q: jax.Array,
        lp: jax.Array,
        grad: jax.Array,
        step_size: jax.Array,
        inv_mass_diag: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        k_mom, k_mh = jax.random.split(key)
        mass_sqrt = jnp.sqrt(1.0 / inv_mass_diag)
        p0 = mass_sqrt * jax.random.normal(k_mom, (dim,), dtype=jnp.float64)

        def _leapfrog_body(i: int, state: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
            q_c, p_c, lp_c, g_c = state
            p_half = p_c + 0.5 * step_size * g_c
            q_next = q_c + step_size * (inv_mass_diag * p_half)
            lp_next, g_next = fp64.value_and_grad(q_next)
            p_next = p_half + 0.5 * step_size * g_next
            return (q_next, p_next, lp_next, g_next)

        q_prop, p_prop, lp_prop, g_prop = jax.lax.fori_loop(
            0, N_LEAPFROG, _leapfrog_body, (q, p0, lp, grad)
        )

        # Hamiltonian energy (note: p^T M^{-1} p / 2)
        kin0 = 0.5 * jnp.sum(inv_mass_diag * (p0**2))
        kin1 = 0.5 * jnp.sum(inv_mass_diag * (p_prop**2))
        log_alpha = (lp_prop - kin1) - (lp - kin0)
        log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)

        accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_alpha
        q_out = jnp.where(accept, q_prop, q)
        lp_out = jnp.where(accept, lp_prop, lp)
        g_out = jnp.where(accept, g_prop, grad)
        alpha = jnp.minimum(1.0, jnp.exp(jnp.minimum(0.0, log_alpha)))
        return q_out, lp_out, g_out, alpha

    @jax.jit
    def _run_all(q_start: jax.Array, key: jax.Array) -> jax.Array:
        lp0, g0 = fp64.value_and_grad(q_start)
        inv_mass0 = jnp.ones((dim,), dtype=jnp.float64)
        step0 = jnp.asarray(0.1 / jnp.sqrt(float(dim)), dtype=jnp.float64)

        # Warmup with dual-averaging step size & Welford diagonal variance
        target_accept = 0.65
        mu = jnp.log(10.0 * step0)
        gamma = 0.05
        t0_da = 10.0
        kappa = 0.75

        def warmup_step(carry, k):
            q, lp, g, log_step, log_step_bar, h_bar, m_mean, m_m2, inv_m, idx = carry
            step = jnp.exp(log_step)
            q_n, lp_n, g_n, alpha = _hmc_step(q, lp, g, step, inv_m, k)

            # Dual averaging update
            w = 1.0 / (idx + t0_da)
            h_bar = (1.0 - w) * h_bar + w * (target_accept - alpha)
            log_step = mu - (jnp.sqrt(idx) / gamma) * h_bar
            w_bar = idx ** (-kappa)
            log_step_bar = w_bar * log_step + (1.0 - w_bar) * log_step_bar

            # Welford online variance after initial burn-in
            count = jnp.maximum(1.0, idx - 49.0)
            delta = q_n - m_mean
            m_mean_new = jnp.where(idx >= 50.0, m_mean + delta / count, m_mean)
            delta2 = q_n - m_mean_new
            m_m2_new = jnp.where(idx >= 50.0, m_m2 + delta * delta2, m_m2)
            var_est = jnp.where(
                idx >= 80.0,
                jnp.clip(m_m2_new / jnp.maximum(1.0, count - 1.0), 1e-4, 1e3),
                inv_m,
            )
            inv_m_new = jnp.where(idx >= 80.0, var_est, inv_m)

            return (
                q_n,
                lp_n,
                g_n,
                log_step,
                log_step_bar,
                h_bar,
                m_mean_new,
                m_m2_new,
                inv_m_new,
                idx + 1.0,
            ), None

        keys = jax.random.split(key, n_warmup + n_samples)
        init_carry = (
            q_start,
            lp0,
            g0,
            jnp.log(step0),
            jnp.log(step0),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.zeros((dim,), dtype=jnp.float64),
            jnp.zeros((dim,), dtype=jnp.float64),
            inv_mass0,
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        final_w, _ = jax.lax.scan(warmup_step, init_carry, keys[:n_warmup])
        q_w, lp_w, g_w, _, log_step_bar, _, _, _, inv_m_w, _ = final_w
        fixed_step = jnp.exp(log_step_bar)

        def sample_step(carry, k):
            q, lp, g = carry
            q_n, lp_n, g_n, _ = _hmc_step(q, lp, g, fixed_step, inv_m_w, k)
            return (q_n, lp_n, g_n), q_n

        _, samples = jax.lax.scan(sample_step, (q_w, lp_w, g_w), keys[n_warmup:])
        return samples

    return _run_all(q0, k_run)
