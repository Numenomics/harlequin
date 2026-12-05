"""Mutable solver for 02_highd_svgd: High-Dimensional Stein Variational Gradient Descent.

Paradigm: Hybrid Matrix-Valued IMQ SVGD (Wang et al. 2019) + Eigen-Sliced IMQ
SVGD (Gong et al. 2020) with exact Stein identity (unit weights on both the
score and kernel divergence terms so E_p[A_p K] = 0 identically).

At each step, given a regularized empirical-covariance preconditioner
Q = 0.5 * Cov(X) + 0.5 * diag(Cov(X)) + 0.1 * I with eigendecomposition
Q = V diag(lambda) V^T, the matrix-valued PSD kernel is:

    K(x, y) = (1 - w_s) * Q * k_IMQ((x - y)^T Q^{-1} (x - y) / h_0)
            + w_s * sum_{m=1}^d lambda_m (v_m v_m^T) * k_IMQ((v_m^T (x - y))^2 / h_m)

where k_IMQ(u) = (1 + u)^(-1/2) is the inverse multi-quadric kernel.
Both summands are symmetric PSD matrix-valued kernels and satisfy the exact
Stein identity E_{x~p}[K(x, y) grad log p(x) + div_x K(x, y)] = 0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

_W_SLICED = 0.35
_IMQ_BETA = 0.5


def _regularized_cov(particles: jax.Array) -> jax.Array:
    """Regularized shrinkage covariance preconditioner Q (d, d), strictly SPD."""
    n, d = particles.shape
    xc = particles - jnp.mean(particles, axis=0, keepdims=True)
    cov = (xc.T @ xc) / jnp.maximum(n - 1.0, 1.0)
    diag_cov = jnp.diag(jnp.diag(cov))
    return 0.5 * cov + 0.5 * diag_cov + 0.1 * jnp.eye(d, dtype=particles.dtype)


def compute_kernel(particles: jax.Array) -> jax.Array:
    """Compute the (N, N) symmetric PSD scalar trace Gram matrix."""
    x = jnp.asarray(particles, dtype=jnp.float64)
    n, d = x.shape
    tri = jnp.triu_indices(n, k=1)
    log_n = jnp.log(n + 1.0)

    Q = _regularized_cov(x)
    evals, evecs = jnp.linalg.eigh(Q)
    evals = jnp.maximum(evals, 1e-4)

    # 1. Preconditioned full-d IMQ kernel
    z = x @ evecs  # (n, d)
    dz = z[:, None, :] - z[None, :, :]  # (n, n, d)
    dz2 = dz**2
    r2 = jnp.sum(dz2 / evals[None, None, :], axis=-1)  # (n, n)
    h0 = jnp.maximum(jnp.median(r2[tri]) / (jnp.sqrt(d) * log_n), 0.1)
    k_mv = (1.0 + r2 / h0) ** (-_IMQ_BETA)

    # 2. Eigen-sliced 1D projected IMQ kernels (average across eigenvectors)
    hj = jnp.maximum(jnp.median(dz2[tri[0], tri[1], :], axis=0) / log_n, 1e-4)
    k_sl = jnp.mean((1.0 + dz2 / hj[None, None, :]) ** (-_IMQ_BETA), axis=-1)

    return (1.0 - _W_SLICED) * k_mv + _W_SLICED * k_sl


def _hybrid_svgd_velocity(particles: jax.Array, grads: jax.Array) -> jax.Array:
    """Exact Stein velocity for the hybrid Matrix-Valued + Eigen-Sliced IMQ kernel."""
    n, d = particles.shape
    tri = jnp.triu_indices(n, k=1)
    log_n = jnp.log(n + 1.0)

    Q = _regularized_cov(particles)
    evals, evecs = jnp.linalg.eigh(Q)
    evals = jnp.maximum(evals, 1e-4)

    # Project particles and gradients into the eigenbasis of Q: z = X V, g_z = G V.
    # In this basis Q = diag(evals) and Q^{-1} = diag(1 / evals), avoiding explicit
    # matrix inversion while computing both kernel terms in one pass.
    z = particles @ evecs  # (n, d)
    g_z = grads @ evecs  # (n, d)
    # dz[k, i, m] = z_{k,m} - z_{i,m}
    dz = z[:, None, :] - z[None, :, :]  # (n, n, d)
    dz2 = dz**2

    # --- Component 1: Matrix-Valued IMQ kernel K_mv(x, y) = Q * (1 + r2 / h0)^(-beta) ---
    r2 = jnp.sum(dz2 / evals[None, None, :], axis=-1)  # (n, n)
    h0 = jnp.maximum(jnp.median(r2[tri]) / (jnp.sqrt(d) * log_n), 0.1)
    inv_b0 = 1.0 / (1.0 + r2 / h0)
    k_mv = inv_b0**_IMQ_BETA
    dk_mv = (2.0 * _IMQ_BETA / h0) * (k_mv * inv_b0)  # (n, n)

    # In eigenbasis: (Q g_k)_m = evals_m * g_{z,k,m}; (Q grad_{x_k} k_mv)_m = dk_mv * (z_{i,m} - z_{k,m})
    score_mv_z = (k_mv.T @ g_z) * evals[None, :]  # (n, d)
    rep_mv_z = jnp.sum((-dz) * dk_mv[:, :, None], axis=0)  # (n, d)
    phi_mv_z = (score_mv_z + rep_mv_z) / n

    # --- Component 2: Eigen-Sliced IMQ kernel sum_m lambda_m (v_m v_m^T) k_m(z_m, w_m) ---
    hj = jnp.maximum(jnp.median(dz2[tri[0], tri[1], :], axis=0) / log_n, 1e-4)  # (d,)
    inv_bj = 1.0 / (1.0 + dz2 / hj[None, None, :])  # (n, n, d)
    k_sl = inv_bj**_IMQ_BETA
    dk_sl = (2.0 * _IMQ_BETA / hj[None, None, :]) * (k_sl * inv_bj)  # (n, n, d)

    score_sl_z = jnp.einsum("kij,kj->ij", k_sl, g_z) * evals[None, :]  # (n, d)
    rep_sl_z = jnp.sum((-dz) * dk_sl, axis=0) * evals[None, :]  # (n, d)
    phi_sl_z = (score_sl_z + rep_sl_z) / n

    phi_z = (1.0 - _W_SLICED) * phi_mv_z + _W_SLICED * phi_sl_z
    return phi_z @ evecs.T


def svgd_sample(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
    n_particles: int = 64,
    n_steps: int = 250,
    lr: float = 0.25,
) -> np.ndarray:
    """Run Hybrid Matrix-Valued + Eigen-Sliced IMQ SVGD with exact Stein identity."""
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(rng.normal(0.0, 2.5, size=(n_particles, dim)), dtype=jnp.float64)

    grad_fn = jax.vmap(counted_target.grad_log_prob)
    alpha = 0.9

    def _step(carry, _):
        x, hist = carry
        grads = jnp.clip(grad_fn(x), -1e3, 1e3)
        phi = _hybrid_svgd_velocity(x, grads)

        hist = alpha * hist + (1.0 - alpha) * (phi**2)
        step = lr * phi / (jnp.sqrt(hist) + 1e-6)
        return (x + step, hist), None

    init_hist = jnp.zeros_like(x0)
    (final_x, _), _ = jax.lax.scan(_step, (x0, init_hist), None, length=int(n_steps))
    return np.asarray(final_x, dtype=np.float64)
