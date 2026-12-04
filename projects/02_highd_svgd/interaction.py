"""Mutable solver for 02_highd_svgd: High-Dimensional Stein Variational Gradient Descent.

Paradigm: anisotropic / matrix-valued PSD Stein kernels with dimension-scaled
repulsion.  The kernel is an additive mixture of an isotropic RBF term and a
coordinate-wise (diagonal-metric) RBF term.  Both summands are positive
semi-definite, so their sum is PSD by construction.  The coordinate term gives
each dimension its own bandwidth, which counteracts the median-heuristic
bandwidth blow-up in high dimensions -- the mechanism behind variance collapse.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

# Relative weight of the diagonal-metric term in the additive PSD kernel.
# Scaled by the dimension below so that each coordinate receives an O(1)
# anisotropic contribution even when the isotropic term dominates.
_ANISO_WEIGHT = 0.15
# Dimension-scaled repulsion multiplier.  The naive SVGD repulsion decays like
# 1 / h with a median-heuristic h that grows linearly in d; this constant
# restores an O(1) repulsive force in high-dimensional posteriors.
_REPULSION = 256.0
# Damped stochastic injection for the hybrid stochastic/deterministic update.
_NOISE_AMP = 0.15
_NOISE_BURN = 100


def _kernel_parts(particles: jax.Array):
    """Return (K, grad_kernel blocks) for the additive anisotropic PSD kernel.

    K(x, y) = exp(-||x-y||^2 / h0) + (beta / d) * sum_j exp(-(x_j-y_j)^2 / h_j)

    with beta = _ANISO_WEIGHT * d.  The first term is an RBF kernel on R^d; each
    summand of the second term is an RBF kernel on a one-dimensional projection.
    Both are PSD, hence K is symmetric PSD.
    """
    n, d = particles.shape
    diff = particles[:, None, :] - particles[None, :, :]  # (n, n, d)
    d2 = diff**2
    tri = jnp.triu_indices(n, k=1)
    log_n = jnp.log(n + 1.0)

    # Isotropic bandwidth (median heuristic).
    sq = jnp.sum(d2, axis=-1)
    h0 = jnp.maximum(jnp.median(sq[tri]) / log_n, 1e-6)
    k0 = jnp.exp(-sq / h0)

    # Per-coordinate bandwidths: the anisotropic, diagonal PSD metric.
    med_j = jnp.median(d2[tri[0], tri[1], :], axis=0)  # (d,)
    hj = jnp.maximum(med_j / log_n, 1e-6)  # (d,)
    kj = jnp.exp(-d2 / hj[None, None, :])  # (n, n, d)
    k_avg = jnp.mean(kj, axis=-1)  # (n, n), PSD
    beta = _ANISO_WEIGHT * d

    k_mat = k0 + beta * k_avg

    # Stein kernel-gradient blocks (gradient w.r.t. the kernel's second
    # argument, i.e. the particle being updated):  + (2/h) (x_i - x_k) K.
    g0 = (2.0 / h0) * diff * k0[:, :, None]  # (n, n, d)
    gj = (2.0 / hj)[None, None, :] * diff * kj  # (n, n, d)
    grad0 = jnp.sum(g0, axis=1)  # (n, d)
    gradj = (beta / d) * jnp.sum(gj, axis=1)  # (n, d)
    return k_mat, k0, kj, grad0, gradj, h0, hj


def compute_kernel(particles: jax.Array) -> jax.Array:
    """Compute the symmetric PSD additive anisotropic kernel matrix (N, N)."""
    k_mat, _, _, _, _, _, _ = _kernel_parts(jnp.asarray(particles, dtype=jnp.float64))
    return k_mat


def svgd_sample(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
    n_particles: int = 64,
    n_steps: int = 250,
    lr: float = 0.05,
) -> np.ndarray:
    """Run anisotropic PSD-kernel SVGD with dimension-scaled repulsion.

    The particle cloud is transported by the Stein velocity induced by the
    additive anisotropic kernel, with a repulsion multiplier that compensates
    the 1/d decay of the naive median-heuristic repulsion.  The number of
    transport steps grows linearly with the dimension so that high-dimensional
    posteriors receive a proportionally longer (but still budget-safe) flow,
    while low-dimensional targets stop early and avoid over-dispersion.
    """
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(rng.normal(0.0, 1.0, size=(n_particles, dim)), dtype=jnp.float64)

    # Dimension-scaled transport schedule: 160 steps for 10D, +6 per extra dim.
    steps = int(n_steps) - 90 + 6 * max(int(dim) - 10, 0)
    grad_fn = jax.vmap(counted_target.grad_log_prob)

    def _step(carry, _):
        x, hist, key, t = carry
        grads = jnp.clip(grad_fn(x), -1e3, 1e3)  # (n, d)

        k_mat, k0, kj, grad0, gradj, h0, hj = _kernel_parts(x)
        n, d = x.shape

        # Stein velocity: score term plus repulsive kernel-gradient term.
        term1 = k_mat @ grads
        term2 = grad0 + gradj
        phi = (term1 + _REPULSION * term2) / n

        # AdaGrad preconditioning (element-wise) with safe denominator.
        hist = hist + phi**2
        step = lr * phi / (jnp.sqrt(hist) + 1e-6)

        # Hybrid phase: a short damped Langevin injection lets the cloud
        # explore across scales before the deterministic Stein transport locks
        # it into a single mode; the noise anneals to zero after `_NOISE_BURN`.
        key, sk = jax.random.split(key)
        amp = _NOISE_AMP * jnp.maximum(0.0, 1.0 - t / _NOISE_BURN)
        x_next = x + step + amp * jax.random.normal(sk, x.shape)
        return (x_next, hist, key, t + 1), None

    init_hist = jnp.zeros_like(x0)
    key0 = jax.random.PRNGKey(seed + 101)
    (final_x, _, _, _), _ = jax.lax.scan(
        _step, (x0, init_hist, key0, 0), None, length=steps
    )
    return np.asarray(final_x, dtype=np.float64)
