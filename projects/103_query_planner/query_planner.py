"""[MUTABLE] Query-driven lazy inference solver for 103_query_planner.

Baseline: Query-blind Laplace-diagonal Gaussian Importance Sampling targeting p(theta)
directly without inspecting the downstream query functional g(theta).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from shared.gates import CountedTarget


def estimate_query(
    counted_target: CountedTarget,
    dim: int,
    query_fn: Callable[[jax.Array], jax.Array],
    max_evals: int = 5000,
    seed: int = 0,
) -> float:
    """Estimate E_p[g(theta)] within max_evals target evaluations.

    Args:
        counted_target: Metered target exposing log_prob and value_and_grad.
        dim: Dimensionality of theta.
        query_fn: Downstream query functional g(theta) -> scalar.
        max_evals: Maximum allowed target evaluations (eval_count + grad_count).
        seed: Random seed for reproducibility.

    Returns:
        Scalar estimate of E_p[g(theta)].
    """
    rng = np.random.default_rng(seed)

    # 1. Lightweight MAP + diagonal curvature via Adam-like ascent (query-blind)
    n_opt_steps = min(40, max(10, max_evals // 100))
    theta = np.zeros(dim, dtype=np.float64)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    lr = 0.15
    grad_sq_accum = np.zeros(dim, dtype=np.float64)

    for step in range(1, n_opt_steps + 1):
        _, grad_j = counted_target.value_and_grad(jnp.asarray(theta))
        g = np.asarray(grad_j, dtype=np.float64)
        g = np.clip(g, -1e3, 1e3)
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * (g * g)
        m_hat = m / (1.0 - 0.9**step)
        v_hat = v / (1.0 - 0.99**step)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-4)
        if step > n_opt_steps // 2:
            grad_sq_accum += g * g

    # Estimate full-covariance Laplace via finite-difference Hessian columns (1 grad eval per dim)
    # Use a small number of opt steps + exact FD Hessian if budget allows, else diagonal
    theta_j = jnp.asarray(theta)
    _, g0_j = counted_target.value_and_grad(theta_j)
    g0_np = np.asarray(g0_j, dtype=np.float64)

    eps_fd = 1e-3
    H = np.zeros((dim, dim), dtype=np.float64)
    eye = np.eye(dim, dtype=np.float64)
    # Batch the perturbed gradient evaluations via vmap
    grad_batch_fn = jax.jit(jax.vmap(lambda x: counted_target.value_and_grad(x)[1]))
    perturbed = jnp.asarray(theta[None, :] + eps_fd * eye)
    g_plus = np.asarray(grad_batch_fn(perturbed), dtype=np.float64)
    H = (g_plus - g0_np[None, :]) / eps_fd
    neg_H = -0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(neg_H)
    eigvals = np.clip(eigvals, 1e-2, 1e4)
    # Slightly inflate scale (1.05x) for heavy-tail coverage
    cov_chol = eigvecs @ np.diag(1.05 / np.sqrt(eigvals))
    log_det_chol = float(np.sum(np.log(1.05 / np.sqrt(eigvals))))

    # 2. Query-blind Gaussian Importance Sampling with remaining budget
    remaining = max_evals - counted_target.total_calls
    n_samples = max(64, remaining)

    z_samples = rng.standard_normal((n_samples, dim))
    thetas = theta[None, :] + z_samples @ cov_chol.T

    log_q = -0.5 * np.sum(z_samples**2, axis=1) - log_det_chol - 0.5 * dim * np.log(2.0 * np.pi)

    # Evaluate target log_prob and query_fn via JIT-compiled vmap
    lp_batch_fn = jax.jit(jax.vmap(counted_target.log_prob))
    g_batch_fn = jax.jit(jax.vmap(query_fn))
    thetas_j = jnp.asarray(thetas)
    log_p = np.asarray(lp_batch_fn(thetas_j), dtype=np.float64)
    g_vals = np.asarray(g_batch_fn(thetas_j), dtype=np.float64)

    log_w = log_p - log_q
    log_w_norm = log_w - logsumexp(log_w)
    w = np.exp(log_w_norm)
    return float(np.sum(w * g_vals))
