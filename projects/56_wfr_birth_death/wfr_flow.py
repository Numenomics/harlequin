"""[MUTABLE] WFR Birth-Death Particle Flow: SVGD transport + Fisher-Rao birth-death."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def run_particle_flow(
    counted_target: CountedTarget,
    dim: int,
    n_particles: int = 64,
    n_steps: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """Run a 64-particle WFR flow for <= 500 steps and return shape ``(n_particles, dim)``.

    Combines SVGD (Wasserstein transport) with probabilistic Fisher-Rao birth-death
    updates driven by the centered rate alpha_i = (log p(x_i) - log q_KDE(x_i)) - mean.
    At equilibrium q_KDE = p (up to a constant), alpha_i = 0 and the kill rate vanishes.
    """
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(rng.normal(0.0, 2.5, size=(n_particles, dim)), dtype=jnp.float64)

    batch_vg = jax.vmap(counted_target.value_and_grad)
    lr = 0.08
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    dt_fr = 0.05
    alpha_clip = 20.0
    key = jax.random.PRNGKey(seed + 1009)
    eye_mask = jnp.eye(n_particles, dtype=jnp.bool_)

    def loo_diag_kde_log_density(x_pos):
        """Leave-one-out diagonal-scaled Gaussian KDE log-density."""
        coord_std = jnp.maximum(jnp.std(x_pos, axis=0), 1e-3)
        x_scaled = x_pos / coord_std[None, :]
        diff_s = x_scaled[:, None, :] - x_scaled[None, :, :]
        sq_dist_s = jnp.sum(diff_s**2, axis=-1)
        # Off-diagonal median in whitened coordinates for bandwidth
        med_s = jnp.median(sq_dist_s)
        bw_sq = jnp.maximum(med_s / (2.0 * jnp.log(n_particles + 1.0)), 1e-4)
        log_k = -sq_dist_s / (2.0 * bw_sq)
        log_k = jnp.where(eye_mask, -1e30, log_k)
        lse = jax.scipy.special.logsumexp(log_k, axis=1)
        norm = (
            jnp.log(float(n_particles - 1))
            + 0.5 * dim * jnp.log(2.0 * jnp.pi * bw_sq)
            + jnp.sum(jnp.log(coord_std))
        )
        return lse - norm, jnp.sqrt(bw_sq) * coord_std

    def step(carry, t):
        x, m, v = carry
        step_key = jax.random.fold_in(key, t)
        k_kill, k_birth, k_noise = jax.random.split(step_key, 3)

        logp, grads = batch_vg(x)  # (N,), (N, D)
        grads = jnp.clip(grads, -50.0, 50.0)

        diff = x[:, None, :] - x[None, :, :]  # (N, N, D)
        sq_dist = jnp.sum(diff**2, axis=-1)  # (N, N)
        med = jnp.median(sq_dist)
        h = jnp.maximum(med / jnp.log(n_particles + 1.0), 1e-4)

        # SVGD Wasserstein transport step
        k_mat = jnp.exp(-sq_dist / h)
        grad_k = (-2.0 / h) * k_mat[:, :, None] * diff
        phi = (k_mat @ grads + jnp.sum(grad_k, axis=0)) / n_particles

        # Adam ascent
        m_new = beta1 * m + (1.0 - beta1) * phi
        v_new = beta2 * v + (1.0 - beta2) * (phi**2)
        t_f = t.astype(jnp.float64) + 1.0
        m_hat = m_new / (1.0 - beta1**t_f)
        v_hat = v_new / (1.0 - beta2**t_f)
        x_svgd = x + lr * m_hat / (jnp.sqrt(v_hat) + eps_adam)

        # Fisher-Rao birth-death step (Lu-Lu-Nolen 2019):
        # alpha_i = (log p(x_i) - log q_KDE(x_i)) - mean_j(...)
        log_q, jitter_scale = loo_diag_kde_log_density(x)
        raw_alpha = logp - log_q
        alpha = raw_alpha - jnp.mean(raw_alpha)
        alpha = jnp.clip(alpha, -alpha_clip, alpha_clip)

        # Death rate lambda_i^- = max(-alpha_i, 0); vanishes when alpha_i = 0.
        death_rate = jnp.maximum(-alpha, 0.0)
        p_kill = 1.0 - jnp.exp(-dt_fr * death_rate)
        u_kill = jax.random.uniform(k_kill, shape=(n_particles,))
        kill_mask = u_kill < p_kill

        # Birth distribution q_j proportional to birth rate max(alpha_j, 0).
        birth_rate = jnp.maximum(alpha, 0.0)
        birth_sum = jnp.sum(birth_rate)
        birth_probs = jnp.where(
            birth_sum > 1e-12,
            birth_rate / jnp.maximum(birth_sum, 1e-12),
            jnp.full((n_particles,), 1.0 / n_particles),
        )
        cdf = jnp.cumsum(birth_probs)
        cdf = cdf / jnp.maximum(cdf[-1], 1e-12)
        u_birth = jax.random.uniform(k_birth, shape=(n_particles,))
        parent_idx = jnp.clip(jnp.searchsorted(cdf, u_birth), 0, n_particles - 1)
        noise = jax.random.normal(k_noise, (n_particles, dim)) * (0.05 * jitter_scale[None, :])
        born = x_svgd[parent_idx] + noise

        do_bd = (t % 10 == 0) & (t >= 20) & (t < n_steps - 20)
        effective_kill = kill_mask & do_bd

        x_final = jnp.where(effective_kill[:, None], born, x_svgd)
        m_final = jnp.where(effective_kill[:, None], 0.0, m_new)
        v_final = jnp.where(effective_kill[:, None], 0.0, v_new)

        return (x_final, m_final, v_final), None

    run_jit = jax.jit(
        lambda init_x: jax.lax.scan(
            step,
            (init_x, jnp.zeros_like(init_x), jnp.zeros_like(init_x)),
            jnp.arange(n_steps),
        )[0][0]
    )
    final_x = run_jit(x0)
    return np.asarray(final_x, dtype=np.float64)
