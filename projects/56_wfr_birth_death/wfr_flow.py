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
    """Run a 64-particle flow for <= 500 steps and return shape ``(n_particles, dim)``.

    WFR: SVGD (Wasserstein transport) + Fisher-Rao birth-death teleportation.
    Birth-death uses log p(x) - log q_KDE(x) discrepancy to replace low-fitness
    particles with jittered copies of high-fitness ones, preserving particle count.
    """
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(rng.normal(0.0, 2.5, size=(n_particles, dim)), dtype=jnp.float64)

    batch_vg = jax.vmap(counted_target.value_and_grad)
    lr = 0.08
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    key = jax.random.PRNGKey(seed + 1009)

    def kde_log_density(sq_dist, bandwidth):
        # log q(x_i) = logsumexp_j(-||xi-xj||^2/(2*bw^2)) - log(N) - d/2*log(2*pi*bw^2)
        log_k = -sq_dist / (2.0 * bandwidth * bandwidth)
        lse = jax.scipy.special.logsumexp(log_k, axis=1)
        norm = jnp.log(n_particles) + 0.5 * dim * jnp.log(2.0 * jnp.pi * bandwidth * bandwidth)
        return lse - norm

    def step(carry, t):
        x, m, v = carry
        step_key = jax.random.fold_in(key, t)
        logp, grads = batch_vg(x)  # (N,), (N,D)
        grads = jnp.clip(grads, -50.0, 50.0)

        diff = x[:, None, :] - x[None, :, :]  # (N,N,D)
        sq_dist = jnp.sum(diff**2, axis=-1)  # (N,N)
        med = jnp.median(sq_dist)
        h = jnp.maximum(med / jnp.log(n_particles + 1.0), 1e-4)

        # SVGD kernel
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

        # Fisher-Rao birth-death teleportation: replace low-fitness particles
        bw = jnp.sqrt(jnp.maximum(h / 2.0, 1e-4))
        log_q = kde_log_density(sq_dist + jnp.eye(n_particles) * 1e6, bw)
        fitness = logp - log_q
        fitness = fitness - jnp.mean(fitness)

        n_replace = 4
        order = jnp.argsort(fitness)
        dead_idx = order[:n_replace]
        birth_idx = order[n_particles - n_replace :][::-1]

        noise_scale = 0.05 * jnp.sqrt(jnp.maximum(h, 1e-6))
        noise = jax.random.normal(step_key, (n_replace, dim)) * noise_scale
        born = x_svgd[birth_idx] + noise

        replace_mask = jnp.zeros(n_particles, dtype=jnp.bool_)
        replace_mask = replace_mask.at[dead_idx].set(True)
        born_full = jnp.zeros_like(x_svgd)
        born_full = born_full.at[dead_idx].set(born)
        x_new = jnp.where(replace_mask[:, None], born_full, x_svgd)

        # Reset Adam state only for teleported particles
        m_out = jnp.where(replace_mask[:, None], 0.0, m_new)
        v_out = jnp.where(replace_mask[:, None], 0.0, v_new)

        do_bd = (t % 10 == 0) & (t > 20) & (t < n_steps - 20)
        x_final = jnp.where(do_bd, x_new, x_svgd)
        m_final = jnp.where(do_bd, m_out, m_new)
        v_final = jnp.where(do_bd, v_out, v_new)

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
