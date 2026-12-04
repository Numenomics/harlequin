"""Generative Twisting / TDS-style SMC solver (Project 30).

Twisted Diffusion Sampler with moment-matched Gaussian likelihood projections
and Feynman-Kac incremental weights. Uses the analytical GMM prior to compute
exact p(x0|x_t) moments for the twisting potential.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _x0_posterior_moments(target, x_t: np.ndarray, alpha_t: float, sigma_t: float):
    """Exact per-particle mean and isotropic variance of p(x0 | x_t) for the GMM prior.

    Returns:
        m: (B, D) posterior mean E[x0 | x_t]
        v: (B,) isotropic variance scalar (trace/dim) of Cov[x0 | x_t]
        resp: (B, K) component responsibilities
        v_k: (K,) per-component posterior variance
    """
    x_t = np.asarray(x_t, dtype=np.float64)
    mu = target.prior_means  # (K, D)
    s2 = target.prior_stds ** 2  # (K,)
    log_w_prior = np.log(target.prior_weights)  # (K,)

    alpha2 = alpha_t * alpha_t
    sigma2 = max(sigma_t * sigma_t, 1e-12)
    # p(x_t | k) = N(x_t; alpha_t * mu_k, (alpha_t^2 * s_k^2 + sigma_t^2) I)
    var_xt_k = alpha2 * s2 + sigma2  # (K,)
    diff = x_t[:, None, :] - alpha_t * mu[None, :, :]  # (B, K, D)
    log_norm = -0.5 * target.dim * np.log(2.0 * np.pi * var_xt_k)
    comp_lp = (
        -0.5 * np.sum((diff ** 2) / var_xt_k[None, :, None], axis=-1)
        + log_norm[None, :]
        + log_w_prior[None, :]
    )
    lse = logsumexp(comp_lp, axis=-1, keepdims=True)
    resp = np.exp(comp_lp - lse)  # (B, K)

    # p(x0 | x_t, k) posterior moments
    v_k = 1.0 / (1.0 / s2 + alpha2 / sigma2)  # (K,)
    m_k = v_k[None, :, None] * (
        mu[None, :, :] / s2[None, :, None] + (alpha_t / sigma2) * x_t[:, None, :]
    )  # (B, K, D)

    m = np.sum(resp[:, :, None] * m_k, axis=1)  # (B, D)
    sq = np.sum((m_k - m[:, None, :]) ** 2, axis=-1)  # (B, K)
    v = np.sum(resp * (v_k[None, :] + sq / target.dim), axis=-1)  # (B,)
    v = np.maximum(v, 1e-8)
    return m, v, resp, v_k


def _log_projected_likelihood(target, m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """log N(y; A m, sigma_y^2 I + v * A A^T) for each particle (scalar v per particle)."""
    A = target.A
    y = target.y
    obs_dim = target.obs_dim
    sigma2 = target.sigma_y ** 2

    pred = (A @ m.T).T  # (B, obs_dim)
    resid = y[None, :] - pred  # (B, obs_dim)

    if not hasattr(target, "_AAT_eig"):
        AAT = A @ A.T
        d, Q = np.linalg.eigh(AAT)
        target._AAT_eig = (d, Q)
    d, Q = target._AAT_eig  # d: (obs_dim,), Q: (obs_dim, obs_dim)

    z = resid @ Q  # (B, obs_dim)
    evals = sigma2 + v[:, None] * d[None, :]  # (B, obs_dim)
    evals = np.maximum(evals, 1e-10)
    maha = np.sum((z ** 2) / evals, axis=-1)
    logdet = np.sum(np.log(evals), axis=-1)
    return -0.5 * (obs_dim * np.log(2.0 * np.pi) + logdet + maha)


def _grad_log_projected_likelihood_wrt_m(target, m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Gradient of log projected likelihood w.r.t. m (B, D), holding v fixed."""
    A = target.A
    y = target.y
    sigma2 = target.sigma_y ** 2

    pred = (A @ m.T).T
    resid = y[None, :] - pred  # (B, obs_dim)

    d, Q = target._AAT_eig
    z = resid @ Q  # (B, obs_dim)
    evals = sigma2 + v[:, None] * d[None, :]
    evals = np.maximum(evals, 1e-10)
    Qz_scaled = (z / evals) @ Q.T  # (B, obs_dim)
    return Qz_scaled @ A  # (B, D)


def _systematic_resample(rng: np.random.Generator, weights: np.ndarray) -> np.ndarray:
    n = len(weights)
    u0 = rng.uniform() / n
    u = u0 + np.arange(n) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, u)
    return np.clip(idx, 0, n - 1)


def run_twisted_smc(
    target,
    dim: int,
    n_particles: int = 32,
    n_steps: int = 40,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 32-particle Twisted-SMC from t=1 (prior noise) to t=0 (posterior).

    Uses moment-matched Gaussian twisting potentials and Feynman-Kac
    incremental weights with systematic resampling.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_particles, dim))
    log_w = np.zeros(n_particles, dtype=np.float64)

    ts = np.linspace(1.0, 0.01, n_steps)
    beta = 3.0  # VP-SDE constant rate

    # Initial potential
    alpha_0 = float(np.exp(-0.5 * beta * ts[0]))
    sigma_0 = float(np.sqrt(max(1.0 - alpha_0 ** 2, 1e-6)))
    m0, v0, _, _ = _x0_posterior_moments(target, x, alpha_0, sigma_0)
    log_psi_prev = _log_projected_likelihood(target, m0, v0)

    for step_idx, t in enumerate(ts):
        dt = float(ts[step_idx] - ts[step_idx + 1]) if step_idx < n_steps - 1 else float(ts[step_idx] * 0.5)
        dt = max(dt, 1e-4)
        alpha_t = float(np.exp(-0.5 * beta * t))
        sigma_t = float(np.sqrt(max(1.0 - alpha_t ** 2, 1e-6)))
        sigma2 = max(sigma_t * sigma_t, 1e-12)

        # Prior score and exact x0|x_t moments
        score_prior, _ = target.prior_score_and_tweedie(x, alpha_t, sigma_t)
        m_t, v_t, resp, v_k = _x0_posterior_moments(target, x, alpha_t, sigma_t)
        log_psi_t = _log_projected_likelihood(target, m_t, v_t)

        # Jacobian factor for dm/dx_t (linearized GMM mean, ignoring d(resp)/dx_t term)
        jac_scalar = np.sum(resp * (v_k[None, :] * (alpha_t / sigma2)), axis=-1)  # (B,)
        jac_scalar = np.clip(jac_scalar, 0.0, 2.0 / max(alpha_t, 1e-3))

        grad_m = _grad_log_projected_likelihood_wrt_m(target, m_t, v_t)  # (B,D)
        grad_twist = grad_m * jac_scalar[:, None]

        # Guidance tempering: ramp up as t -> 0
        lam = float(np.clip(1.0 - t + 0.05, 0.1, 1.0))

        # Reverse VP-SDE drift with twisted score
        total_score = score_prior + lam * grad_twist
        drift = -0.5 * beta * x - beta * total_score

        noise = rng.normal(size=x.shape) if step_idx < n_steps - 1 else 0.0
        x_new = x - drift * dt + np.sqrt(beta * max(dt, 0.0)) * noise
        x_new = np.where(np.isfinite(x_new), x_new, x)

        # Feynman-Kac incremental weight
        if step_idx < n_steps - 1:
            t_next = float(ts[step_idx + 1])
            alpha_n = float(np.exp(-0.5 * beta * t_next))
            sigma_n = float(np.sqrt(max(1.0 - alpha_n ** 2, 1e-6)))
            m_n, v_n, _, _ = _x0_posterior_moments(target, x_new, alpha_n, sigma_n)
            log_psi_next = _log_projected_likelihood(target, m_n, v_n)
            w_inc = (log_psi_next - log_psi_t)
        else:
            # Final: exact likelihood potential at t~0
            ll_final = target.log_likelihood(x_new)
            log_psi_next = ll_final
            w_inc = (log_psi_next - log_psi_t)

        log_w = log_w + w_inc
        log_w = np.where(np.isfinite(log_w), log_w, -1e30)

        # Systematic resampling when ESS drops below N/2
        lw_norm = log_w - logsumexp(log_w)
        ess = 1.0 / float(np.sum(np.exp(2.0 * lw_norm)))
        if ess < 0.5 * n_particles and step_idx < n_steps - 1:
            probs = np.exp(lw_norm)
            probs = probs / np.sum(probs)
            idx = _systematic_resample(rng, probs)
            x_new = x_new[idx]
            log_psi_next = log_psi_next[idx]
            log_w = np.zeros(n_particles, dtype=np.float64)

        x = x_new
        log_psi_prev = log_psi_next

    # Small final correction: replace projected potential with exact likelihood
    ll_final = target.log_likelihood(x)
    log_w = log_w + (ll_final - log_psi_prev)
    log_w = np.where(np.isfinite(log_w), log_w, -1e30)
    log_weights = log_w - logsumexp(log_w)
    return x, log_weights
