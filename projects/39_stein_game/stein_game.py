"""Stein Game / KSD Pushforward solver (Project 39).

Paradigm-true minimax adversarial Stein-critic / multi-scale IMQ-KSD game:
- Generator: full affine pushforward G_phi(z) = mu + L z (lower-triangular L),
  capturing correlations for ill-conditioned/correlated Gaussian targets.
- Kernel Stein critic (adversarial): multi-scale IMQ Stein directions with
  softmax weights over scales. The critic ascends on per-scale KSD estimates
  to emphasize the hardest scale; the generator descends the weighted
  discrepancy (minimax game over scale mixture).
Target access is score-only (grad_log_prob_batch).
"""

from __future__ import annotations

import numpy as np


def _imq_stein_direction(x: np.ndarray, scores: np.ndarray, scale: float) -> np.ndarray:
    """IMQ-kernel Stein RKHS direction for one scale (U-statistic, no diagonal)."""
    b, d = x.shape
    diff = x[:, None, :] - x[None, :, :]  # (B, B, D)
    sq_dist = np.sum(diff ** 2, axis=-1)
    inv = 1.0 / (2.0 * d * (scale * scale))
    base = 1.0 + inv * sq_dist
    k = base ** (-0.5)
    np.fill_diagonal(k, 0.0)

    attract = k.T @ scores
    dk = inv * (base ** (-1.5))
    np.fill_diagonal(dk, 0.0)
    repulse = np.sum(diff * dk[:, :, None], axis=1)
    return (attract + repulse) / max(b - 1, 1)


def _imq_ksd_estimate(x: np.ndarray, scores: np.ndarray, scale: float) -> float:
    """Scalar IMQ-KSD estimate for adversarial scale weighting."""
    b, d = x.shape
    diff = x[:, None, :] - x[None, :, :]
    sq_dist = np.sum(diff ** 2, axis=-1)
    inv = 1.0 / (2.0 * d * (scale * scale))
    base = 1.0 + inv * sq_dist
    k = base ** (-0.5)
    dk = inv * (base ** (-1.5))
    tr_term = d * inv * (base ** (-1.5)) - 3.0 * (inv * inv) * sq_dist * (base ** (-2.5))
    s_dot = scores @ scores.T
    si_diff = np.sum(scores[:, None, :] * diff, axis=-1)
    sj_diff = np.sum(scores[None, :, :] * diff, axis=-1)
    u = s_dot * k + si_diff * dk - sj_diff * dk + tr_term
    np.fill_diagonal(u, 0.0)
    return float(np.sum(u) / max(b * (b - 1), 1))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def fit_and_sample_stein_game(
    target,
    dim: int,
    n_samples: int = 512,
    seed: int = 0,
    n_steps: int = 155,
    batch_size: int = 64,
    lr: float = 0.05,
) -> np.ndarray:
    """Fit full-affine pushforward via adversarial multi-scale IMQ-Stein game."""
    rng = np.random.default_rng(seed)

    # Generator: G(z) = mu + L z, L lower-triangular
    mu = np.zeros(dim, dtype=np.float64)
    L = np.eye(dim, dtype=np.float64) * 0.9

    # Adam state
    m_mu = np.zeros(dim)
    v_mu = np.zeros(dim)
    m_L = np.zeros((dim, dim))
    v_L = np.zeros((dim, dim))

    # Adversarial multi-scale kernel Stein critic
    scales = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    log_w = np.zeros(len(scales), dtype=np.float64)
    critic_lr = 0.25

    tril = np.tril(np.ones((dim, dim), dtype=np.float64))

    for step in range(1, n_steps + 1):
        z = rng.normal(size=(batch_size, dim))
        x = mu[None, :] + z @ L.T
        scores = target.grad_log_prob_batch(x)

        # --- Critic (adversarial): ascend on per-scale KSD to weight hardest scales ---
        ksd_vals = np.array([_imq_ksd_estimate(x, scores, float(s)) for s in scales])
        w = _softmax(log_w)
        grad_logw = w * (ksd_vals - np.sum(w * ksd_vals))
        log_w = log_w + critic_lr * grad_logw
        log_w = log_w - np.max(log_w)
        w = _softmax(log_w)

        # --- Generator: minimize weighted multi-scale Stein discrepancy ---
        phi = np.zeros((batch_size, dim), dtype=np.float64)
        for wi, s in zip(w, scales):
            if wi > 1e-3:
                phi = phi + wi * _imq_stein_direction(x, scores, float(s))

        g_mu = np.mean(phi, axis=0)
        g_L = (phi.T @ z) / batch_size
        g_L = g_L * tril

        # Adam
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        m_mu = beta1 * m_mu + (1 - beta1) * g_mu
        v_mu = beta2 * v_mu + (1 - beta2) * (g_mu * g_mu)
        m_L = beta1 * m_L + (1 - beta1) * g_L
        v_L = beta2 * v_L + (1 - beta2) * (g_L * g_L)
        mh_mu = m_mu / (1 - beta1 ** step)
        vh_mu = v_mu / (1 - beta2 ** step)
        mh_L = m_L / (1 - beta1 ** step)
        vh_L = v_L / (1 - beta2 ** step)

        lr_t = lr * (1.0 - 0.3 * step / n_steps)
        mu = mu + lr_t * mh_mu / (np.sqrt(vh_mu) + eps_adam)
        L = L + lr_t * mh_L / (np.sqrt(vh_L) + eps_adam)
        L = L * tril

        # Stabilize: keep Cholesky well-conditioned (non-degenerate)
        diag = np.clip(np.diag(L), 0.12, 4.0)
        np.fill_diagonal(L, diag)
        off = L - np.diag(diag)
        L = np.diag(diag) + np.clip(off, -3.0, 3.0)

    z_out = rng.normal(size=(n_samples, dim))
    return mu[None, :] + z_out @ L.T
