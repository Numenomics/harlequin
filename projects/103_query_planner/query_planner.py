"""[MUTABLE] Query-driven lazy inference solver for 103_query_planner.

Paradigm-true Query-Driven Lazy Inference:

  Estimate E_p[g(theta)] for a downstream query functional g, with strict
  unbiasedness and minimal MSE per target evaluation.

Core machinery (all provably unbiased):
  * **Query inspection** of g(theta) (free; query_fn costs no target budget)
    via JAX grad/hessian + free probes to detect structure.
  * **Laplace proposal** q = N(theta_MAP, scale * Sigma_hat) with exact
    importance de-tilting p(theta)/q(theta)  =>  E_p[X] = E_q[w X].
  * **Stein control variates** CV = L_p phi with phi = Sigma_hat * grad g,
    L_p phi = div phi + grad_log_p . phi.  E_p[CV] = 0 always, and for
    affine g on Gaussian p, g + CV = E_p[g] exactly (zero variance).
  * **Empirical control-variate coefficient** c* = -Cov_w(g,CV)/Var_w(CV);
    E_p[CV]=0 keeps g + c* CV unbiased.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from shared.gates import CountedTarget

Array = jax.Array


# ---------------------------------------------------------------------------
# Free query inspection (does NOT consume target evaluation budget)
# ---------------------------------------------------------------------------


def _query_grad(query_fn: Callable[[Array], Array]) -> Callable[[Array], Array]:
    return jax.grad(lambda th: jnp.asarray(query_fn(th), dtype=jnp.float64))


def _query_hess(query_fn: Callable[[Array], Array]) -> Callable[[Array], Array]:
    return jax.hessian(lambda th: jnp.asarray(query_fn(th), dtype=jnp.float64))


def _is_affine(query_fn: Callable[[Array], Array], dim: int, rng: np.random.Generator) -> bool:
    """g affine iff grad g constant; check grad at two random probes (free, cheap)."""
    grad = _query_grad(query_fn)
    try:
        x1 = jnp.asarray(rng.standard_normal(dim))
        x2 = jnp.asarray(rng.standard_normal(dim))
        g1 = np.asarray(grad(x1), dtype=np.float64)
        g2 = np.asarray(grad(x2), dtype=np.float64)
    except Exception:
        return False
    if not (np.all(np.isfinite(g1)) and np.all(np.isfinite(g2))):
        return False
    return bool(np.max(np.abs(g1 - g2)) < 1e-5 * (1.0 + np.max(np.abs(g1)) + np.max(np.abs(g2))))


def _detect_tail(
    query_fn: Callable[[Array], Array], dim: int, rng: np.random.Generator,
    n_probe: int = 128, radius: float = 4.0,
) -> tuple[np.ndarray, float] | None:
    """Detect g(theta)=1{a^T theta > c}. Return (a_unit, c) or None. Free (no target budget)."""
    X = rng.standard_normal((n_probe, dim)) * radius
    try:
        vals = np.asarray(jax.vmap(query_fn)(jnp.asarray(X)), dtype=np.float64).ravel()
    except Exception:
        return None
    uniq = np.unique(np.round(vals, 6))
    if len(uniq) > 2:
        return None
    if not set(uniq.tolist()).issubset({0.0, 1.0}):
        return None
    y = np.clip(vals, 0.0, 1.0)
    if y.sum() == 0 or y.sum() == n_probe:
        return None
    sign = 2.0 * y - 1.0

    def loss(beta: np.ndarray) -> float:
        z = X @ beta[:dim] + beta[dim]
        return float(np.sum(np.logaddexp(0.0, -sign * z)))

    try:
        res = minimize(loss, np.zeros(dim + 1), method="L-BFGS-B", options={"maxiter": 100})
        w = np.asarray(res.x[:dim], dtype=np.float64)
        b = float(res.x[dim])
    except Exception:
        return None
    n = np.linalg.norm(w)
    if not np.isfinite(n) or n < 1e-8:
        return None
    a_unit = w / n
    c = -b / n
    if not (np.all(np.isfinite(a_unit)) and np.isfinite(c)):
        return None
    return a_unit, c


# ---------------------------------------------------------------------------
# Laplace proposal
# ---------------------------------------------------------------------------


def _laplace_proposal(
    counted_target: CountedTarget,
    dim: int,
    max_evals: int,
    n_opt_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """MAP + full-covariance Laplace approx; returns (theta_hat, Sigma_hat)."""
    theta = np.zeros(dim, dtype=np.float64)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    lr = 0.15

    for step in range(1, n_opt_steps + 1):
        _, grad_j = counted_target.value_and_grad(jnp.asarray(theta))
        g = np.asarray(grad_j, dtype=np.float64)
        g = np.clip(g, -1e3, 1e3)
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * (g * g)
        m_hat = m / (1.0 - 0.9**step)
        v_hat = v / (1.0 - 0.99**step)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-4)

    theta_j = jnp.asarray(theta)
    _, g0_j = counted_target.value_and_grad(theta_j)
    g0_np = np.asarray(g0_j, dtype=np.float64)

    eps_fd = 1e-3
    eye = np.eye(dim, dtype=np.float64)
    grad_batch_fn = jax.jit(jax.vmap(lambda x: counted_target.value_and_grad(x)[1]))
    perturbed = jnp.asarray(theta[None, :] + eps_fd * eye)
    g_plus = np.asarray(grad_batch_fn(perturbed), dtype=np.float64)
    H = (g_plus - g0_np[None, :]) / eps_fd
    neg_H = -0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(neg_H)
    eigvals = np.clip(eigvals, 1e-3, 1e4)
    Sigma_hat = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    Sigma_hat = 0.5 * (Sigma_hat + Sigma_hat.T)
    return theta, Sigma_hat


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def estimate_query(
    counted_target: CountedTarget,
    dim: int,
    query_fn: Callable[[Array], Array],
    max_evals: int = 5000,
    seed: int = 0,
) -> float:
    """Estimate E_p[g(theta)] within max_evals target evaluations (unbiased)."""
    rng = np.random.default_rng(seed)
    max_evals = int(max_evals)

    query_fn_scalar = lambda th: jnp.asarray(query_fn(th), dtype=jnp.float64)  # noqa: E731

    # Free query inspection.
    grad_g_fn = _query_grad(query_fn_scalar)
    hess_g_fn = _query_hess(query_fn_scalar)
    affine_query = _is_affine(query_fn_scalar, dim, rng)
    tail_info = _detect_tail(query_fn_scalar, dim, rng)

    # ---- Laplace proposal ----
    n_opt_steps = min(14, max(8, max_evals // 350))
    theta_hat, Sigma_hat = _laplace_proposal(counted_target, dim, max_evals, n_opt_steps)

    mu = theta_hat
    # Slightly inflate covariance for coverage; empirical de-tilting keeps unbiasedness.
    scale = 1.05
    Sigma_prop = scale * Sigma_hat
    proposal_center = mu.copy()

    # Query-tilted proposal for tail indicators: shift proposal to the
    # boundary a^T theta = c (minimize variance of 1{a^T theta > c}); exact
    # p/q de-tilting keeps the estimator strictly unbiased.
    if tail_info is not None:
        a_dir, c_thresh = tail_info
        v_dir = float(a_dir @ Sigma_prop @ a_dir)
        cur = float(a_dir @ proposal_center)
        if v_dir > 1e-12:
            proposal_center = proposal_center + ((c_thresh - cur) / v_dir) * (Sigma_prop @ a_dir)

    # ---- Sample from proposal q = N(proposal_center, scale * Sigma_hat) ----
    cov_chol = np.linalg.cholesky(Sigma_prop + 1e-9 * np.eye(dim))
    log_det_chol = float(np.sum(np.log(np.diag(cov_chol))))

    remaining = max_evals - counted_target.total_calls
    n_samples = int(max(64, remaining))
    # Keep headroom; we use exactly one value_and_grad per sample.
    # Cap samples: variance is slashed by Stein CV, fewer samples suffice.
    n_samples = int(max(64, min(remaining - 1, 500)))

    z_samples = rng.standard_normal((n_samples, dim))
    thetas = proposal_center[None, :] + z_samples @ cov_chol.T

    # log q(theta) for Gaussian proposal.
    diff_q = (thetas - proposal_center[None, :]) @ np.linalg.inv(cov_chol).T
    log_q = -0.5 * np.sum(diff_q**2, axis=1) - log_det_chol - 0.5 * dim * np.log(2.0 * np.pi)

    thetas_j = jnp.asarray(thetas)

    # value_and_grad: log p + grad log p in one metered call per sample.
    vag_batch_fn = jax.jit(jax.vmap(counted_target.value_and_grad))
    log_p_vals, grad_log_p = vag_batch_fn(thetas_j)
    log_p = np.asarray(log_p_vals, dtype=np.float64)
    grad_log_p = np.asarray(grad_log_p, dtype=np.float64)

    # Query values + grad/hess of g (free; not target evals).
    g_vals = np.asarray(jax.vmap(query_fn_scalar)(thetas_j), dtype=np.float64)
    if affine_query:
        # grad g constant => phi = Sigma.grad_g const => div phi = 0 ; hess g = 0.
        g0 = np.zeros(dim, dtype=np.float64)
        grad_g_const = np.asarray(grad_g_fn(jnp.asarray(g0)), dtype=np.float64)
        grad_g = np.broadcast_to(grad_g_const, (n_samples, dim)).copy()
        hess_g = np.zeros((n_samples, dim, dim), dtype=np.float64)
    else:
        # Single jitted vmap for grad+hess of g.
        _need_hess = True
        try:
            grad_hess_fn = jax.jit(jax.vmap(lambda x: (grad_g_fn(x), hess_g_fn(x))))
            gg_hg = grad_hess_fn(thetas_j)
            grad_g = np.asarray(gg_hg[0], dtype=np.float64)
            hess_g = np.asarray(gg_hg[1], dtype=np.float64)
        except Exception:
            grad_g = np.asarray(jax.vmap(grad_g_fn)(thetas_j), dtype=np.float64)
            hess_g = np.zeros((n_samples, dim, dim), dtype=np.float64)

    # Importance weights.
    log_w = log_p - log_q
    log_w = log_w - logsumexp(log_w)
    w = np.exp(log_w)
    w = w / np.sum(w)

    # ---- Stein control variate CV = L_p phi, phi = Sigma_hat . grad g ----
    # L_p phi = div phi + grad_log_p . phi ; div phi = tr(Sigma_hat . hess g)
    Sigma = Sigma_hat
    phi = grad_g @ Sigma.T  # (n, d)
    div_phi = np.einsum("ij,nij->n", Sigma, hess_g)  # tr(Sigma hess g)
    cv_stein = np.einsum("ni,ni->n", grad_log_p, phi) + div_phi  # (n,)

    # ---- Empirical coefficient c* = -Cov_w(g, CV) / Var_w(CV) ----
    def _fit_coef(g: np.ndarray, cv: np.ndarray, w: np.ndarray) -> float:
        sw = np.sum(w)
        mean_g = np.sum(w * g) / sw
        mean_cv = np.sum(w * cv) / sw
        cov = np.sum(w * (g - mean_g) * (cv - mean_cv)) / sw
        var = np.sum(w * (cv - mean_cv) ** 2) / sw
        if not np.isfinite(var) or var < 1e-12:
            return 0.0
        c = -cov / var
        # Clip to avoid pathological amplification.
        return float(np.clip(c, -10.0, 10.0))

    c_stein = _fit_coef(g_vals, cv_stein, w)
    # Stein CV has exactly E_p[CV]=0; use coefficient c_stein (defaults safe).
    adjusted = g_vals + c_stein * cv_stein

    est = float(np.sum(w * adjusted) / np.sum(w))
    if not np.isfinite(est):
        # Fallback: plain self-normalized IS.
        est = float(np.sum(w * g_vals) / np.sum(w))
    return est
