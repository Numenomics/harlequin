"""Baseline Zero-Autodiff Fixed-Point / Black-Box VI: REINFORCE + LOO baseline.

Optimizes a diagonal Gaussian variational family q(x) = N(mu, diag(sigma^2))
using only zeroth-order log_prob evaluations (<= 2,000 calls, zero autodiff).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def fit_bbvi(
    no_grad_target,
    dim: int,
    seed: int = 0,
    n_steps: int = 100,
    batch_size: int = 20,
    n_samples: int = 512,
    lr_mu: float = 0.08,
    lr_ls: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit diagonal Gaussian via REINFORCE with Leave-One-Out control variate.

    Returns:
        samples: ``(n_samples, dim)`` draws from ``q``.
        log_q: ``(n_samples,)`` exact normalized log-densities under ``q``.
        mu: ``(dim,)`` fitted mean.
        sigma: ``(dim,)`` fitted standard deviations.
    """
    rng = np.random.default_rng(seed)
    mu = np.zeros((dim,), dtype=np.float64)
    log_sigma = np.zeros((dim,), dtype=np.float64)

    # Adam moments
    m_mu = np.zeros_like(mu)
    v_mu = np.zeros_like(mu)
    m_ls = np.zeros_like(log_sigma)
    v_ls = np.zeros_like(log_sigma)

    for step in range(1, n_steps + 1):
        sigma = np.exp(np.clip(log_sigma, -4.0, 3.0))
        z = rng.normal(size=(batch_size, dim))
        x = mu[None, :] + sigma[None, :] * z

        log_p = np.array(
            [float(no_grad_target.log_prob(jnp.asarray(xi, dtype=jnp.float64))) for xi in x],
            dtype=np.float64,
        )
        log_q = -0.5 * np.sum(z ** 2, axis=-1) - np.sum(np.log(sigma)) - 0.5 * dim * np.log(2.0 * np.pi)
        elbo_terms = log_p - log_q
        elbo_terms = np.clip(elbo_terms, -1e4, 1e4)

        # Leave-One-Out control variate
        total = np.sum(elbo_terms)
        baseline = (total - elbo_terms) / max(batch_size - 1, 1)
        adv = elbo_terms - baseline

        # Score functions for N(mu, diag(sigma^2))
        score_mu = z / sigma[None, :]
        score_ls = z ** 2 - 1.0

        # Maximize ELBO -> ascent step on adv * score
        g_mu = np.mean(adv[:, None] * score_mu, axis=0)
        g_ls = np.mean(adv[:, None] * score_ls, axis=0)
        g_mu = np.clip(g_mu, -50.0, 50.0)
        g_ls = np.clip(g_ls, -50.0, 50.0)

        b1, b2, eps = 0.9, 0.999, 1e-8
        m_mu = b1 * m_mu + (1.0 - b1) * g_mu
        v_mu = b2 * v_mu + (1.0 - b2) * (g_mu ** 2)
        m_ls = b1 * m_ls + (1.0 - b1) * g_ls
        v_ls = b2 * v_ls + (1.0 - b2) * (g_ls ** 2)

        mu += lr_mu * (m_mu / (1.0 - b1 ** step)) / (np.sqrt(v_mu / (1.0 - b2 ** step)) + eps)
        log_sigma += lr_ls * (m_ls / (1.0 - b1 ** step)) / (np.sqrt(v_ls / (1.0 - b2 ** step)) + eps)
        log_sigma = np.clip(log_sigma, -4.0, 3.0)

    sigma = np.exp(log_sigma)
    z_out = rng.normal(size=(n_samples, dim))
    samples = mu[None, :] + sigma[None, :] * z_out
    log_q_out = -0.5 * np.sum(z_out ** 2, axis=-1) - np.sum(np.log(sigma)) - 0.5 * dim * np.log(2.0 * np.pi)
    return samples, log_q_out, mu, sigma
