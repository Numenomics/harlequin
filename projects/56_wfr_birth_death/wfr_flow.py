"""[MUTABLE] WFR Birth-Death Particle Flow (baseline: pure RBF-kernel SVGD)."""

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

    Baseline: Pure RBF-kernel SVGD with median heuristic bandwidth and Adam
    updates (zero birth-death).
    """
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(rng.normal(0.0, 2.5, size=(n_particles, dim)), dtype=jnp.float64)

    batch_vg = jax.vmap(counted_target.value_and_grad)
    lr = 0.08
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def svgd_step(carry, t):
        x, m, v = carry
        _, grads = batch_vg(x)  # (N, D)
        grads = jnp.clip(grads, -50.0, 50.0)

        diff = x[:, None, :] - x[None, :, :]  # (N, N, D)
        sq_dist = jnp.sum(diff**2, axis=-1)  # (N, N)
        med = jnp.median(sq_dist)
        h = jnp.maximum(med / jnp.log(n_particles + 1.0), 1e-4)

        k_mat = jnp.exp(-sq_dist / h)  # (N, N)
        grad_k = (-2.0 / h) * k_mat[:, :, None] * diff  # (N, N, D)

        phi = (k_mat @ grads + jnp.sum(grad_k, axis=0)) / n_particles

        # Adam ascent along SVGD direction phi
        m_new = beta1 * m + (1.0 - beta1) * phi
        v_new = beta2 * v + (1.0 - beta2) * (phi**2)
        t_f = t.astype(jnp.float64) + 1.0
        m_hat = m_new / (1.0 - beta1**t_f)
        v_hat = v_new / (1.0 - beta2**t_f)
        x_new = x + lr * m_hat / (jnp.sqrt(v_hat) + eps)
        return (x_new, m_new, v_new), None

    run_jit = jax.jit(
        lambda init_x: jax.lax.scan(
            svgd_step,
            (init_x, jnp.zeros_like(init_x), jnp.zeros_like(init_x)),
            jnp.arange(n_steps),
        )[0][0]
    )
    final_x = run_jit(x0)
    return np.asarray(final_x, dtype=np.float64)
