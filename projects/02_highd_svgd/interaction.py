"""Mutable solver for 02_highd_svgd: High-Dimensional Stein Variational Gradient Descent."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def compute_kernel(particles: jax.Array) -> jax.Array:
    """Compute the (N, N) RBF kernel matrix with median-heuristic bandwidth."""
    n = particles.shape[0]
    diff = particles[:, None, :] - particles[None, :, :]
    sq_dists = jnp.sum(diff**2, axis=-1)
    # Upper-triangle pairwise squared distances for median heuristic
    tri_idx = jnp.triu_indices(n, k=1)
    med_sq = jnp.median(sq_dists[tri_idx])
    h = jnp.maximum(med_sq / jnp.log(n + 1.0), 1e-6)
    return jnp.exp(-sq_dists / h)


def svgd_sample(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
    n_particles: int = 64,
    n_steps: int = 250,
    lr: float = 0.05,
) -> np.ndarray:
    """Run standard RBF-kernel SVGD with AdaGrad and median heuristic."""
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(rng.normal(0.0, 1.0, size=(n_particles, dim)), dtype=jnp.float64)

    grad_fn = jax.vmap(counted_target.grad_log_prob)

    def _step(carry, _):
        x, hist_grad = carry
        grads = grad_fn(x)  # (N, D)
        grads = jnp.clip(grads, -1e3, 1e3)

        n = x.shape[0]
        diff = x[:, None, :] - x[None, :, :]  # (N, N, D)
        sq_dists = jnp.sum(diff**2, axis=-1)
        tri_idx = jnp.triu_indices(n, k=1)
        med_sq = jnp.median(sq_dists[tri_idx])
        h = jnp.maximum(med_sq / jnp.log(n + 1.0), 1e-6)
        k_mat = jnp.exp(-sq_dists / h)  # (N, N)

        # grad_{x_i} K(x_i, x_j) = -(2/h) * (x_i - x_j) * K(x_i, x_j)
        # SVGD update: (1/N) sum_i [ K(x_i, x_j) grad log p(x_i) + grad_{x_i} K(x_i, x_j) ]
        term1 = k_mat @ grads  # (N, D)
        term2 = (2.0 / h) * jnp.sum(k_mat[:, :, None] * diff, axis=1)  # (N, D)
        phi = (term1 + term2) / n

        # AdaGrad preconditioner
        hist_grad = hist_grad + phi**2
        step = lr * phi / (jnp.sqrt(hist_grad) + 1e-6)
        x_next = x + step
        return (x_next, hist_grad), None

    init_hist = jnp.zeros_like(x0)
    (final_x, _), _ = jax.lax.scan(_step, (x0, init_hist), None, length=n_steps)
    return np.asarray(final_x, dtype=np.float64)
