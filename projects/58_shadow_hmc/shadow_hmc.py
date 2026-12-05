"""[MUTABLE] Shadow-Hamiltonian Compensated HMC via 4th-order VEFRL splitting.

Uses the 4th-order Velocity Extended Forest-Ruth Like (VEFRL; Omelyan, Mryglod,
and Folk 2002) symplectic integrator, whose modified (shadow) Hamiltonian cancels
the O(h^2) term exactly: H_tilde = H + h^4 H_4 + O(h^6). This allows giant
macro-steps with small energy error while keeping exact Metropolis-Hastings
detailed balance on the true Hamiltonian H.

During warmup, each chain adapts a diagonal inverse mass matrix (Welford online
variance) and step size (Hoffman-Gelman dual averaging), then freezes both
before the sampling phase so the post-warmup kernel is strictly time-homogeneous.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

# Omelyan-Mryglod-Folk (2002) 4th-order VEFRL symplectic coefficients.
# Palindromic kick weights (XI, CHI, C3, CHI, XI) sum to 1.
# Palindromic drift weights (W1, W2, W2, W1) sum to 1.
_XI = 0.1786178958448091
_LAM = -0.2123418310626054
_CHI = -0.06626458266981849
_W1 = 0.5 * (1.0 - 2.0 * _LAM)
_W2 = _LAM
_C3 = 1.0 - 2.0 * (_CHI + _XI)

N_MACRO_STEPS = 2
INIT_STEP_SIZE = 0.55
TARGET_ACCEPT = 0.72


def run_chains(
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Run 4th-order VEFRL shadow-Hamiltonian compensated HMC chains.

    Returns an array of shape ``(n_chains, n_samples, dim)``.
    """
    n_macro = N_MACRO_STEPS
    total_steps = n_warmup + n_samples
    w_mass_start = max(int(0.15 * n_warmup), 1)
    w_mass_end = max(int(0.75 * n_warmup), w_mass_start + 10)

    def one_chain(key: jax.Array, q0: jax.Array) -> jax.Array:
        lp0, g0 = counted_target.value_and_grad(q0)

        def vefrl_trajectory(q, p, lp, g, h, inv_m):
            def macro_step(_, state):
                q_s, p_s, lp_s, g_s = state
                # Kick 1 (uses carried gradient)
                p_s = p_s + (_XI * h) * g_s
                # Drift 1
                q_s = q_s + (_W1 * h) * (inv_m * p_s)
                # Kick 2
                lp_s, g_s = counted_target.value_and_grad(q_s)
                p_s = p_s + (_CHI * h) * g_s
                # Drift 2
                q_s = q_s + (_W2 * h) * (inv_m * p_s)
                # Kick 3
                lp_s, g_s = counted_target.value_and_grad(q_s)
                p_s = p_s + (_C3 * h) * g_s
                # Drift 3
                q_s = q_s + (_W2 * h) * (inv_m * p_s)
                # Kick 4
                lp_s, g_s = counted_target.value_and_grad(q_s)
                p_s = p_s + (_CHI * h) * g_s
                # Drift 4
                q_s = q_s + (_W1 * h) * (inv_m * p_s)
                # Kick 5 (evaluates final lp, g at q_prop)
                lp_s, g_s = counted_target.value_and_grad(q_s)
                p_s = p_s + (_XI * h) * g_s
                return q_s, p_s, lp_s, g_s

            return jax.lax.fori_loop(0, n_macro, macro_step, (q, p, lp, g))

        # Dual averaging constants (Hoffman & Gelman 2014)
        gamma = 0.05
        t0_da = 10.0
        kappa = 0.75

        def step_fn(carry, step_and_key):
            step_idx, k = step_and_key
            (
                q,
                lp,
                g,
                inv_m,
                log_eps,
                log_eps_bar,
                h_bar,
                da_t,
                mu_da,
                w_count,
                w_mean,
                w_m2,
            ) = carry

            k_mom, k_acc = jax.random.split(k)
            is_warmup = step_idx < n_warmup
            h = jnp.exp(jnp.where(is_warmup, log_eps, log_eps_bar))
            h = jnp.clip(h, 1e-4, 3.0)

            # Sample momentum p ~ N(0, M) where M = diag(1 / inv_m)
            z = jax.random.normal(k_mom, (dim,), dtype=jnp.float64)
            p0 = z / jnp.sqrt(inv_m)
            h0 = -lp + 0.5 * jnp.sum(z**2)

            q_prop, p_prop, lp_prop, g_prop = vefrl_trajectory(q, p0, lp, g, h, inv_m)
            h_prop = -lp_prop + 0.5 * jnp.sum(inv_m * (p_prop**2))

            log_acc = h0 - h_prop
            valid = jnp.isfinite(log_acc) & jnp.all(jnp.isfinite(q_prop)) & jnp.all(jnp.isfinite(g_prop))
            accept_prob = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_acc, 0.0))), 0.0)
            accept = valid & (jnp.log(jax.random.uniform(k_acc)) < log_acc)

            q_next = jnp.where(accept, q_prop, q)
            lp_next = jnp.where(accept, lp_prop, lp)
            g_next = jnp.where(accept, g_prop, g)

            # Warmup: Welford online diagonal variance estimation
            in_mass_window = (step_idx >= w_mass_start) & (step_idx < w_mass_end)
            w_count_new = jnp.where(in_mass_window, w_count + 1.0, w_count)
            delta = q_next - w_mean
            w_mean_new = jnp.where(in_mass_window, w_mean + delta / jnp.maximum(w_count_new, 1.0), w_mean)
            delta2 = q_next - w_mean_new
            w_m2_new = jnp.where(in_mass_window, w_m2 + delta * delta2, w_m2)

            # Freeze diagonal inverse mass matrix at w_mass_end (regularized shrinkage)
            freeze_mass = step_idx == (w_mass_end - 1)
            sample_var = w_m2_new / jnp.maximum(w_count_new - 1.0, 1.0)
            shrink_var = (w_count_new / (w_count_new + 5.0)) * sample_var + (5.0 / (w_count_new + 5.0)) * 1.0
            inv_m_cand = jnp.clip(shrink_var, 1e-4, 1e4)
            inv_m_next = jnp.where(freeze_mass, inv_m_cand, inv_m)

            # Warmup: dual averaging on step size (reset right after mass matrix update)
            da_t_new = jnp.where(is_warmup, da_t + 1.0, da_t)
            w_da = 1.0 / (da_t_new + t0_da)
            h_bar_new = jnp.where(
                is_warmup,
                (1.0 - w_da) * h_bar + w_da * (TARGET_ACCEPT - accept_prob),
                h_bar,
            )
            log_eps_new = jnp.where(
                is_warmup,
                jnp.clip(mu_da - (jnp.sqrt(da_t_new) / gamma) * h_bar_new, jnp.log(1e-4), jnp.log(3.0)),
                log_eps,
            )
            m_da = da_t_new ** (-kappa)
            log_eps_bar_new = jnp.where(
                is_warmup,
                m_da * log_eps_new + (1.0 - m_da) * log_eps_bar,
                log_eps_bar,
            )

            # Reset dual averaging accumulators when mass matrix freezes so final warmup tunes h for M
            log_eps_out = jnp.where(freeze_mass, jnp.log(INIT_STEP_SIZE), log_eps_new)
            log_eps_bar_out = jnp.where(freeze_mass, jnp.log(INIT_STEP_SIZE), log_eps_bar_new)
            h_bar_out = jnp.where(freeze_mass, 0.0, h_bar_new)
            da_t_out = jnp.where(freeze_mass, 0.0, da_t_new)
            mu_da_out = jnp.where(freeze_mass, jnp.log(10.0 * INIT_STEP_SIZE), mu_da)

            next_carry = (
                q_next,
                lp_next,
                g_next,
                inv_m_next,
                log_eps_out,
                log_eps_bar_out,
                h_bar_out,
                da_t_out,
                mu_da_out,
                w_count_new,
                w_mean_new,
                w_m2_new,
            )
            return next_carry, q_next

        init_log_eps = jnp.log(jnp.asarray(INIT_STEP_SIZE, dtype=jnp.float64))
        init_carry = (
            q0,
            lp0,
            g0,
            jnp.ones((dim,), dtype=jnp.float64),
            init_log_eps,
            init_log_eps,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.log(jnp.asarray(10.0 * INIT_STEP_SIZE, dtype=jnp.float64)),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.zeros((dim,), dtype=jnp.float64),
            jnp.zeros((dim,), dtype=jnp.float64),
        )
        keys = jax.random.split(key, total_steps)
        _, traj = jax.lax.scan(step_fn, init_carry, (jnp.arange(total_steps), keys))
        return traj[n_warmup:]

    run_all = jax.jit(jax.vmap(one_chain))
    master_key = jax.random.PRNGKey(seed)
    k_init, k_chains = jax.random.split(master_key)
    q_init = 0.25 * jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64)
    chain_keys = jax.random.split(k_chains, n_chains)

    return np.asarray(run_all(chain_keys, q_init), dtype=np.float64)
