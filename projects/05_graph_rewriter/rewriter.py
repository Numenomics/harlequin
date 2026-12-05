"""Mutable solver for 05_graph_rewriter: Automatic Graph-Driven Reparameterization.

Oracle Level 1 (White-Box Symbolic / Graph Access):
Given a traceable JAX ``log_prob_fn`` and dimension ``dim``, this rewriter:
  1. Inspects ``jax.make_jaxpr(log_prob_fn)`` for exponential (``exp``) scale
     primitives that can induce centered hierarchical funnels.
  2. When ``exp`` is present, probes the diagonal negative Hessian
     ``P_ii(theta) = -d^2 log p / d theta_i^2`` along coordinate axes to detect
     exact exponential precision couplings ``log P_ii(theta_k e_k) = c - 2 a_i theta_k``.
     If detected, it constructs an exact triangular non-centering bijection
     ``theta_i = exp(a_i * u_k) * u_i`` for coupled children.
  3. On the resulting non-centered density ``log p_u(u)``, finds the MAP mode
     ``u*`` via L-BFGS-B, computes the exact Hessian ``H = nabla^2 log p_u(u*)``,
     and builds an unbounded lower-triangular affine whitening map
     ``u = u* + (c * L) z`` matched to the fixed vanilla HMC step size.

The composed bijection ``z -> u -> theta`` is smooth, unbounded, surjective
from R^d onto R^d, and has an exact closed-form inverse and log-determinant.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

# Scale factor matching unit-mass fixed vanilla HMC (step_size=0.05, L=5)
# so the transformed z-space has natural frequency ~4.5 (rotation ~1.1 rad/step).
_WHITEN_SCALE = 4.5


def _has_exp_primitive(log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray], dim: int) -> bool:
    """Inspect the JAX computation graph (jaxpr) for exponential scale primitives."""
    try:
        jaxpr = jax.make_jaxpr(log_prob_fn)(jnp.zeros((dim,), dtype=jnp.float64))
        return any(eqn.primitive.name == "exp" for eqn in jaxpr.eqns)
    except Exception:
        return False


def _detect_centered_funnel(
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    dim: int,
) -> tuple[int | None, np.ndarray]:
    """Detect a centered hierarchical funnel parent k and child exponents alpha_i.

    For a centered funnel ``theta_i | theta_k ~ N(0, exp(2 * alpha_i * theta_k))``,
    the diagonal negative Hessian satisfies ``log P_ii(t * e_k) = const - 2 * alpha_i * t``.
    Returns ``(parent_idx, alpha_vec)`` where ``alpha_vec[i] = alpha_i`` for coupled
    children and ``0.0`` otherwise (or ``(None, zeros)`` if no funnel is found).
    """
    if not _has_exp_primitive(log_prob_fn, dim):
        return None, np.zeros(dim, dtype=np.float64)

    # Diagonal of negative Hessian via forward-over-reverse AD (jvp of grad) or full hessian
    hess_fn = jax.jit(jax.hessian(log_prob_fn))
    t_grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)

    # Probe diagonal precision at origin first
    p0 = -np.diag(np.asarray(hess_fn(jnp.zeros((dim,), dtype=jnp.float64)), dtype=np.float64))

    best_parent: int | None = None
    best_alpha = np.zeros(dim, dtype=np.float64)
    best_count = 0

    for k in range(dim):
        # Quick pre-check at t = +1 and t = -1
        e_k = np.zeros(dim, dtype=np.float64)
        e_k[k] = 1.0
        p_pos = -np.diag(np.asarray(hess_fn(jnp.asarray(e_k, dtype=jnp.float64)), dtype=np.float64))
        p_neg = -np.diag(np.asarray(hess_fn(jnp.asarray(-e_k, dtype=jnp.float64)), dtype=np.float64))

        # Candidates where precision changes significantly and stays positive
        valid = (p0 > 1e-8) & (p_pos > 1e-8) & (p_neg > 1e-8)
        valid[k] = False
        if not np.any(valid):
            continue
        rough_slope = 0.5 * (np.log(np.where(valid, p_pos, 1.0)) - np.log(np.where(valid, p_neg, 1.0)))
        if not np.any(valid & (np.abs(rough_slope) >= 0.2)):
            continue

        # Full 5-point linearity test on log P_ii(t * e_k)
        p_pos2 = -np.diag(np.asarray(hess_fn(jnp.asarray(2.0 * e_k, dtype=jnp.float64)), dtype=np.float64))
        p_neg2 = -np.diag(np.asarray(hess_fn(jnp.asarray(-2.0 * e_k, dtype=jnp.float64)), dtype=np.float64))
        p_stack = np.stack([p_neg2, p_neg, p0, p_pos, p_pos2], axis=0)  # (5, dim)

        alpha_k = np.zeros(dim, dtype=np.float64)
        count_k = 0
        for i in range(dim):
            if i == k:
                continue
            vals = p_stack[:, i]
            if not np.all(np.isfinite(vals)) or np.any(vals <= 1e-10):
                continue
            log_vals = np.log(vals)
            # Linear least squares: log_vals ~ intercept + slope * t_grid
            slope = float(np.dot(t_grid, log_vals) / np.dot(t_grid, t_grid))
            intercept = float(np.mean(log_vals))
            resid = float(np.max(np.abs(log_vals - (intercept + slope * t_grid))))
            if resid < 1e-3 and abs(slope) >= 0.2:
                # P_ii ~ exp(-2 * alpha_i * theta_k) => alpha_i = -0.5 * slope
                alpha_k[i] = -0.5 * slope
                count_k += 1

        if count_k > best_count:
            best_count = count_k
            best_parent = k
            best_alpha = alpha_k

    return best_parent, best_alpha


def _fit_laplace_affine(
    log_p_u: Callable[[jnp.ndarray], jnp.ndarray],
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Find MAP mode u* and regularized lower-triangular Cholesky covariance factor L."""
    vag_fn = jax.jit(jax.value_and_grad(log_p_u))
    hess_fn = jax.jit(jax.hessian(log_p_u))

    def _obj(u_np: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = vag_fn(jnp.asarray(u_np, dtype=jnp.float64))
        v_f = float(v)
        g_np = np.asarray(g, dtype=np.float64)
        if not (np.isfinite(v_f) and np.all(np.isfinite(g_np))):
            return 1e12, np.zeros(dim, dtype=np.float64)
        return -v_f, -g_np

    res = minimize(
        _obj,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 40, "ftol": 1e-12, "gtol": 1e-6},
    )
    u_star = np.asarray(res.x, dtype=np.float64)
    if not np.all(np.isfinite(u_star)):
        u_star = np.zeros(dim, dtype=np.float64)

    H = np.asarray(hess_fn(jnp.asarray(u_star, dtype=jnp.float64)), dtype=np.float64)
    if not np.all(np.isfinite(H)):
        return u_star, np.eye(dim, dtype=np.float64)

    prec = -0.5 * (H + H.T)
    evals, evecs = np.linalg.eigh(prec)
    max_ev = float(np.max(np.abs(evals))) if evals.size else 1.0
    floor = max(1e-4, 1e-6 * max_ev)
    evals_safe = np.clip(evals, floor, 1e6)
    cov = (evecs * (1.0 / evals_safe)) @ evecs.T
    cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(dim, dtype=np.float64)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.eye(dim, dtype=np.float64)
    return u_star, L


def build_bijection(
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    dim: int,
) -> tuple[
    Callable[[jnp.ndarray], jnp.ndarray],
    Callable[[jnp.ndarray], jnp.ndarray],
    Callable[[jnp.ndarray], jnp.ndarray],
]:
    """Build an unbounded, target-aware graph reparameterization bijection on R^d.

    Returns ``(forward_fn, inverse_fn, log_abs_det_jac_inv_fn)`` where:
      - ``z = forward_fn(theta)`` maps target coordinates to whitened/non-centered space
      - ``theta = inverse_fn(z)`` maps z back to target coordinates (surjective R^d -> R^d)
      - ``log_abs_det_jac_inv_fn(z)`` returns exact ``log |det d(theta)/d(z)|`` at ``z``.
    """
    parent_idx, alpha_np = _detect_centered_funnel(log_prob_fn, dim)

    if parent_idx is not None:
        alpha_vec = jnp.asarray(alpha_np, dtype=jnp.float64)
        alpha_sum = float(np.sum(alpha_np))

        def log_p_u(u: jnp.ndarray) -> jnp.ndarray:
            theta = u * jnp.exp(alpha_vec * u[parent_idx])
            return log_prob_fn(theta) + alpha_sum * u[parent_idx]

        u_star_np, L_np = _fit_laplace_affine(log_p_u, dim)
        L_scaled_np = _WHITEN_SCALE * L_np

        u_star = jnp.asarray(u_star_np, dtype=jnp.float64)
        L_scaled = jnp.asarray(L_scaled_np, dtype=jnp.float64)
        logdet_L = jnp.asarray(float(np.sum(np.log(np.diag(L_scaled_np)))), dtype=jnp.float64)
        alpha_sum_j = jnp.asarray(alpha_sum, dtype=jnp.float64)

        def inverse_fn(z: jnp.ndarray) -> jnp.ndarray:
            z = jnp.asarray(z, dtype=jnp.float64)
            u = u_star + L_scaled @ z
            return u * jnp.exp(alpha_vec * u[parent_idx])

        def forward_fn(theta: jnp.ndarray) -> jnp.ndarray:
            theta = jnp.asarray(theta, dtype=jnp.float64)
            u = theta * jnp.exp(-alpha_vec * theta[parent_idx])
            return jax.scipy.linalg.solve_triangular(L_scaled, u - u_star, lower=True)

        def log_abs_det_jac_inv_fn(z: jnp.ndarray) -> jnp.ndarray:
            z = jnp.asarray(z, dtype=jnp.float64)
            u_p = u_star[parent_idx] + jnp.dot(L_scaled[parent_idx], z)
            return logdet_L + alpha_sum_j * u_p

        return forward_fn, inverse_fn, log_abs_det_jac_inv_fn

    # Non-funnel smooth posterior: exact unbounded Laplace affine whitening
    u_star_np, L_np = _fit_laplace_affine(log_prob_fn, dim)
    L_scaled_np = _WHITEN_SCALE * L_np

    u_star = jnp.asarray(u_star_np, dtype=jnp.float64)
    L_scaled = jnp.asarray(L_scaled_np, dtype=jnp.float64)
    logdet_L = jnp.asarray(float(np.sum(np.log(np.diag(L_scaled_np)))), dtype=jnp.float64)

    def inverse_fn(z: jnp.ndarray) -> jnp.ndarray:
        z = jnp.asarray(z, dtype=jnp.float64)
        return u_star + L_scaled @ z

    def forward_fn(theta: jnp.ndarray) -> jnp.ndarray:
        theta = jnp.asarray(theta, dtype=jnp.float64)
        return jax.scipy.linalg.solve_triangular(L_scaled, theta - u_star, lower=True)

    def log_abs_det_jac_inv_fn(z: jnp.ndarray) -> jnp.ndarray:
        del z
        return logdet_L

    return forward_fn, inverse_fn, log_abs_det_jac_inv_fn
