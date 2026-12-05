"""Generative Twisting / Twisted Diffusion Sampler (TDS) SMC solver (Project 30).

Implements Twisted Diffusion Sampling (Wu et al., NeurIPS 2023) using strictly
the pretrained score/Tweedie oracle (target.prior_score_and_tweedie) and the
observation model (target.A, target.y, target.sigma_y, target.log_likelihood):

- Score-only Tweedie denoiser m_t = E[x_0 | x_t] with PiGDM variance proxy
  v_t = sigma_t^2 (for VP-SDE where alpha_t^2 + sigma_t^2 = 1).
- Twisting potential:
    log psi_t(x_t) = log N(y; A m_t, sigma_y^2 I + v_t A A^T).
- Exact gradient nabla_{x_t} log psi_t(x_t) via symmetric Tweedie Jacobian
  directional derivative (no access to prior mixture parameters).
- Exact Feynman-Kac / TDS importance weights:
    log w_0 = log psi_0(x_0)
    log w_inc = [log p_rev(x' | x) - log q_tilde(x' | x)]
                + [log psi_next(x') - log psi_t(x)]
  with Gaussian transition noise on every step (including the final step to t=0)
  so the Radon-Nikodym ratio log p_rev - log q_tilde is well-defined and exact.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _get_aat_eig(target) -> tuple[np.ndarray, np.ndarray]:
    if not hasattr(target, "_tds_aat_eig"):
        aat = target.A @ target.A.T
        eigvals, eigvecs = np.linalg.eigh(aat)
        target._tds_aat_eig = (eigvals, eigvecs)
    return target._tds_aat_eig


def _log_psi_and_grad_m(
    target,
    m: np.ndarray,
    v_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute log N(y; A m, sigma_y^2 I + v_t A A^T) and its gradient w.r.t. m."""
    A = target.A
    y = target.y
    obs_dim = target.obs_dim
    sigma2 = target.sigma_y ** 2

    pred = m @ A.T  # (B, obs_dim)
    resid = y[None, :] - pred  # (B, obs_dim)
    d, Q = _get_aat_eig(target)

    z = resid @ Q  # (B, obs_dim)
    evals = np.maximum(sigma2 + v_t * d, 1e-10)  # (obs_dim,)
    maha = np.sum((z ** 2) / evals[None, :], axis=-1)
    logdet = float(np.sum(np.log(evals)))
    log_psi = -0.5 * (obs_dim * np.log(2.0 * np.pi) + logdet + maha)

    grad_m = ((z / evals[None, :]) @ Q.T) @ A  # (B, D)
    return log_psi, grad_m


def _grad_log_psi_wrt_x(
    target,
    x_t: np.ndarray,
    alpha_t: float,
    sigma_t: float,
    grad_m: np.ndarray,
    fd_eps: float = 1e-4,
) -> np.ndarray:
    """Compute (dm_t/dx_t)^T grad_m using symmetry of the Tweedie Jacobian dm_t/dx_t.

    Since m_t(x) = (x + sigma_t^2 grad log p_t(x)) / alpha_t, its Jacobian
    dm_t/dx = (I + sigma_t^2 Hessian log p_t(x)) / alpha_t is symmetric.
    Thus (dm_t/dx)^T g = (dm_t/dx) g, approximated by central finite difference
    strictly through target.prior_score_and_tweedie.
    """
    norms = np.linalg.norm(grad_m, axis=-1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    direction = grad_m / safe_norms

    _, m_plus = target.prior_score_and_tweedie(x_t + fd_eps * direction, alpha_t, sigma_t)
    _, m_minus = target.prior_score_and_tweedie(x_t - fd_eps * direction, alpha_t, sigma_t)
    jvp = (m_plus - m_minus) / (2.0 * fd_eps)
    return jvp * norms


def _systematic_resample(rng: np.random.Generator, weights: np.ndarray) -> np.ndarray:
    n = len(weights)
    u0 = rng.uniform() / n
    u = u0 + np.arange(n) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, u)
    return np.clip(idx, 0, n - 1)


def _vp_alpha_sigma(t: float, beta: float) -> tuple[float, float]:
    alpha_t = float(np.exp(-0.5 * beta * t))
    sigma_t = float(np.sqrt(max(1.0 - alpha_t * alpha_t, 1e-8)))
    return alpha_t, sigma_t


def run_twisted_smc(
    target,
    dim: int,
    n_particles: int = 32,
    n_steps: int = 96,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 32-particle Twisted Diffusion Sampler (TDS) with exact Feynman-Kac weights."""
    rng = np.random.default_rng(seed)
    beta = 3.0  # VP-SDE constant rate
    # Time grid from t=1.0 down to t=0.0 (n_steps transitions)
    ts = np.linspace(1.0, 0.0, n_steps + 1)

    # Initial particles at t = 1.0
    x = rng.normal(0.0, 1.0, size=(n_particles, dim))

    # Initial twisting potential psi_0(x_0) and initial FK weight log_w = log_psi_0
    alpha_0, sigma_0 = _vp_alpha_sigma(float(ts[0]), beta)
    score_curr, m_curr = target.prior_score_and_tweedie(x, alpha_0, sigma_0)
    v_curr = sigma_0 * sigma_0
    log_psi_curr, grad_m_curr = _log_psi_and_grad_m(target, m_curr, v_curr)
    log_w = log_psi_curr.copy()

    # Exact Gaussian likelihood normalizing constant so terminal potential matches log N(y; Ax, sigma_y^2 I)
    ll_const = -0.5 * target.obs_dim * np.log(2.0 * np.pi * (target.sigma_y ** 2))

    for step_idx in range(n_steps):
        t = float(ts[step_idx])
        t_next = float(ts[step_idx + 1])
        dt = max(t - t_next, 1e-5)
        alpha_t, sigma_t = _vp_alpha_sigma(t, beta)

        # Compute exact score-only twisting gradient nabla_{x_t} log psi_t(x_t)
        grad_twist = _grad_log_psi_wrt_x(target, x, alpha_t, sigma_t, grad_m_curr)
        # Clip extreme twisting gradients for numerical stability (proposal-only; exact weight corrects it)
        g_norm = np.linalg.norm(grad_twist, axis=-1, keepdims=True)
        max_g = 15.0
        grad_twist = np.where(g_norm > max_g, grad_twist * (max_g / np.maximum(g_norm, 1e-12)), grad_twist)

        # Untwisted reverse VP-SDE kernel p_rev(x_next | x) = N(mean_p, var_step I)
        var_step = beta * dt
        std_step = float(np.sqrt(var_step))
        mean_p = x + (0.5 * beta * x + beta * score_curr) * dt

        # Guided proposal kernel q_tilde(x_next | x) = N(mean_q, var_step I)
        mean_q = mean_p + (beta * dt) * grad_twist

        # Draw from guided proposal with Gaussian noise on EVERY step (including final step)
        x_new = mean_q + std_step * rng.normal(size=x.shape)

        # Exact Radon-Nikodym transition density ratio: log p_rev(x_new | x) - log q_tilde(x_new | x)
        inv_2var = 0.5 / var_step
        log_p_rev = -inv_2var * np.sum((x_new - mean_p) ** 2, axis=-1)
        log_q_tilde = -inv_2var * np.sum((x_new - mean_q) ** 2, axis=-1)
        log_rn = log_p_rev - log_q_tilde

        # Next twisting potential psi_{k+1}(x_new)
        if step_idx < n_steps - 1:
            alpha_n, sigma_n = _vp_alpha_sigma(t_next, beta)
            score_next, m_next = target.prior_score_and_tweedie(x_new, alpha_n, sigma_n)
            v_next = sigma_n * sigma_n
            log_psi_next, grad_m_next = _log_psi_and_grad_m(target, m_next, v_next)
        else:
            # Terminal potential at t = 0: exact likelihood p(y | x_0)
            score_next = None
            grad_m_next = None
            log_psi_next = target.log_likelihood(x_new) + ll_const

        # Exact Feynman-Kac incremental weight
        log_w = log_w + log_rn + (log_psi_next - log_psi_curr)
        log_w = np.where(np.isfinite(log_w), log_w, -1e30)

        # Systematic resampling when ESS drops below N/2 (not after final step)
        lw_norm = log_w - logsumexp(log_w)
        ess = 1.0 / float(np.sum(np.exp(2.0 * lw_norm)))
        if ess < 0.5 * n_particles and step_idx < n_steps - 1:
            probs = np.exp(lw_norm)
            probs = probs / np.sum(probs)
            idx = _systematic_resample(rng, probs)
            x_new = x_new[idx]
            score_next = score_next[idx]
            grad_m_next = grad_m_next[idx]
            log_psi_next = log_psi_next[idx]
            log_w = np.zeros(n_particles, dtype=np.float64)

        x = x_new
        score_curr = score_next
        grad_m_curr = grad_m_next
        log_psi_curr = log_psi_next

    log_weights = log_w - logsumexp(log_w)
    return x, log_weights
