"""Sample-Free Dual Schrödinger-Bridge Variational Inference (Project 49).

Approximates correlated and multimodal targets using ONLY score queries
(grad_log_prob_batch) via a two-stage Dual Schrödinger-Bridge VI procedure:
  1. Annealed Schrödinger-Bridge particle transport from the reference prior
     N(0, I) to the target using the score-driven bridge SDE, discovering
     separated modes and global scale without log_prob evaluations.
  2. Tractable K-component full-rank Gaussian mixture q_theta(x) initialized
     from the terminal bridge cloud and optimized via exact score-only
     dual-potential / reverse-KL mixture-score gradients:
         grad_{mu_k} KL(q || p) = pi_k E_{q_k}[grad log q_theta(x) - grad log p(x)]
         grad_{L_k}  KL(q || p) = pi_k E_{z}[(grad log q_theta(x) - grad log p(x)) z^T]
     returning exact normalized log_q_fn and i.i.d. draws.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.special import logsumexp

_LOG_2PI = float(np.log(2.0 * np.pi))


def _chol_from_params(log_diag: np.ndarray, offdiag: np.ndarray, dim: int) -> np.ndarray:
    """Build lower-triangular Cholesky factor L with positive diagonal."""
    L = np.zeros((dim, dim), dtype=np.float64)
    idx = np.tril_indices(dim, k=-1)
    L[idx] = offdiag
    L[np.diag_indices(dim)] = np.exp(log_diag)
    return L


def _mixture_log_and_score(
    x: np.ndarray,
    log_weights: np.ndarray,
    means: np.ndarray,
    chols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact normalized log q(x) and exact score grad_x log q(x).

    Args:
        x: (N, D) evaluation points.
        log_weights: (K,) normalized log mixture weights.
        means: (K, D) component means.
        chols: (K, D, D) lower-triangular Cholesky factors.

    Returns:
        log_q: (N,) exact normalized log density.
        score_q: (N, D) exact score grad_x log q(x).
    """
    n, d = x.shape
    k = means.shape[0]
    log_comps = np.empty((n, k), dtype=np.float64)
    comp_scores = np.empty((n, k, d), dtype=np.float64)

    for j in range(k):
        L = chols[j]
        xc = x - means[j][None, :]
        # Solve L z = xc^T  => z = L^{-1} xc
        z = np.linalg.solve(L, xc.T).T
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        log_comps[:, j] = (
            log_weights[j]
            - 0.5 * np.sum(z * z, axis=-1)
            - 0.5 * logdet
            - 0.5 * d * _LOG_2PI
        )
        # grad_x log N(x; mu, L L^T) = -Sigma^{-1} (x - mu) = -L^{-T} z
        comp_scores[:, j, :] = -np.linalg.solve(L.T, z.T).T

    log_q = logsumexp(log_comps, axis=1)
    resp = np.exp(log_comps - log_q[:, None])
    score_q = np.sum(resp[:, :, None] * comp_scores, axis=1)
    return log_q, score_q


def _sb_bridge_warmup(
    target,
    dim: int,
    rng: np.random.Generator,
    n_particles: int = 64,
    n_steps: int = 24,
    dt: float = 0.08,
) -> np.ndarray:
    """Annealed Schrödinger-Bridge SDE from N(0, I) to the target score field."""
    x = rng.standard_normal(size=(n_particles, dim))
    for step in range(n_steps):
        beta = (step + 1) / float(n_steps)
        s_p = np.asarray(target.grad_log_prob_batch(x), dtype=np.float64)
        # Clip extreme gradients for numerical stability during early transport
        norms = np.linalg.norm(s_p, axis=1, keepdims=True)
        s_p = np.where(norms > 20.0, s_p * (20.0 / np.maximum(norms, 1e-12)), s_p)
        drift = beta * s_p - (1.0 - beta) * x
        noise = np.sqrt(2.0 * dt) * rng.standard_normal(size=(n_particles, dim))
        x = x + dt * drift + noise
    return x


def _kmeans_init(
    x: np.ndarray,
    n_components: int,
    rng: np.random.Generator,
    n_iters: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic k-means++ initialization on the terminal bridge cloud."""
    n, d = x.shape
    k = min(n_components, n)
    centers = np.empty((k, d), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = x[first]
    for j in range(1, k):
        d2 = np.min(
            np.sum((x[:, None, :] - centers[None, :j, :]) ** 2, axis=-1),
            axis=1,
        )
        probs = d2 / max(float(np.sum(d2)), 1e-12)
        if not np.all(np.isfinite(probs)) or np.sum(probs) <= 0.0:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=probs))
        centers[j] = x[idx]

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iters):
        d2 = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(d2, axis=1)
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = np.mean(x[mask], axis=0)

    weights = np.empty(k, dtype=np.float64)
    chols = np.empty((k, d, d), dtype=np.float64)
    global_cov = np.atleast_2d(np.cov(x, rowvar=False)) + 0.1 * np.eye(d)
    for j in range(k):
        mask = labels == j
        cnt = int(np.sum(mask))
        weights[j] = max(cnt / float(n), 0.1 / k)
        if cnt > d + 2:
            cov_j = np.atleast_2d(np.cov(x[mask], rowvar=False)) + 0.08 * np.eye(d)
        else:
            cov_j = 0.5 * global_cov + 0.08 * np.eye(d)
        cov_j = 0.5 * (cov_j + cov_j.T)
        evals, evecs = np.linalg.eigh(cov_j)
        evals = np.clip(evals, 0.05, 4.0)
        cov_pd = (evecs * evals) @ evecs.T
        chols[j] = np.linalg.cholesky(cov_pd)

    weights /= float(np.sum(weights))
    return weights, centers, chols


def fit_dual_sbvi(
    target,
    dim: int,
    n_samples: int = 512,
    seed: int = 0,
    n_components: int = 4,
    n_steps: int = 120,
    batch_per_comp: int = 16,
    lr: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit Sample-Free Dual Schrödinger-Bridge VI with a tractable Gaussian mixture.

    Budget: 64 * 24 = 1,536 grad evals for annealed SB particle transport +
    120 * 4 * 16 = 7,680 grad evals for dual mixture-score optimization = 9,216 <= 10,000.
    """
    rng = np.random.default_rng(seed)

    # 1. Annealed Schrödinger-Bridge transport from N(0, I) to target score field
    x_bridge = _sb_bridge_warmup(target, dim, rng, n_particles=64, n_steps=24, dt=0.08)

    # 2. Initialize K-component full-rank Gaussian mixture from terminal bridge cloud
    weights, means, chols_init = _kmeans_init(x_bridge, n_components, rng)
    k = weights.shape[0]
    log_weights = np.log(weights)

    tril_idx = np.tril_indices(dim, k=-1)
    n_off = dim * (dim - 1) // 2
    log_diags = np.empty((k, dim), dtype=np.float64)
    offdiags = np.empty((k, n_off), dtype=np.float64)
    for j in range(k):
        log_diags[j] = np.log(np.maximum(np.diag(chols_init[j]), 1e-3))
        offdiags[j] = chols_init[j][tril_idx]

    # Adam state for (means, log_diags, offdiags)
    m_mu = np.zeros_like(means)
    v_mu = np.zeros_like(means)
    m_ld = np.zeros_like(log_diags)
    v_ld = np.zeros_like(log_diags)
    m_od = np.zeros_like(offdiags)
    v_od = np.zeros_like(offdiags)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    # 3. Dual Schrödinger-Bridge / exact mixture-score reverse-KL optimization
    for t in range(1, n_steps + 1):
        chols = np.stack(
            [_chol_from_params(log_diags[j], offdiags[j], dim) for j in range(k)],
            axis=0,
        )

        # Draw stratified reparameterized samples per component
        z_all = rng.standard_normal(size=(k, batch_per_comp, dim))
        x_list = [means[j][None, :] + z_all[j] @ chols[j].T for j in range(k)]
        x_batch = np.vstack(x_list)

        # Query target score once for the whole batch
        s_p_batch = np.asarray(target.grad_log_prob_batch(x_batch), dtype=np.float64)
        _, s_q_batch = _mixture_log_and_score(x_batch, log_weights, means, chols)

        # Dual potential gradient: diff = grad log q_theta(x) - grad log p(x)
        diff_batch = s_q_batch - s_p_batch

        g_mu = np.empty_like(means)
        g_ld = np.empty_like(log_diags)
        g_od = np.empty_like(offdiags)

        for j in range(k):
            sl = slice(j * batch_per_comp, (j + 1) * batch_per_comp)
            diff_j = diff_batch[sl]
            z_j = z_all[j]
            L_j = chols[j]

            # Exact score-only pathwise gradients of KL(q_theta || p)
            g_mu_j = np.mean(diff_j, axis=0)
            g_L_j = (diff_j.T @ z_j) / float(batch_per_comp)

            g_mu[j] = np.clip(g_mu_j, -10.0, 10.0)
            g_ld[j] = np.clip(np.diag(g_L_j) * np.diag(L_j), -10.0, 10.0)
            g_od[j] = np.clip(g_L_j[tril_idx], -10.0, 10.0)

        # Cosine-decayed Adam step
        lr_t = lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / float(n_steps))))

        m_mu = beta1 * m_mu + (1.0 - beta1) * g_mu
        v_mu = beta2 * v_mu + (1.0 - beta2) * (g_mu ** 2)
        means = means - lr_t * (m_mu / (1.0 - beta1 ** t)) / (
            np.sqrt(v_mu / (1.0 - beta2 ** t)) + eps_adam
        )

        m_ld = beta1 * m_ld + (1.0 - beta1) * g_ld
        v_ld = beta2 * v_ld + (1.0 - beta2) * (g_ld ** 2)
        log_diags = log_diags - lr_t * (m_ld / (1.0 - beta1 ** t)) / (
            np.sqrt(v_ld / (1.0 - beta2 ** t)) + eps_adam
        )

        m_od = beta1 * m_od + (1.0 - beta1) * g_od
        v_od = beta2 * v_od + (1.0 - beta2) * (g_od ** 2)
        offdiags = offdiags - lr_t * (m_od / (1.0 - beta1 ** t)) / (
            np.sqrt(v_od / (1.0 - beta2 ** t)) + eps_adam
        )

        log_diags = np.clip(log_diags, -3.5, 2.0)
        offdiags = np.clip(offdiags, -3.0, 3.0)

    # Final frozen Cholesky factors
    chols_final = np.empty((k, dim, dim), dtype=np.float64)
    for j in range(k):
        L_j = _chol_from_params(log_diags[j], offdiags[j], dim)
        cov_j = 0.5 * (L_j @ L_j.T + (L_j @ L_j.T).T) + 1e-8 * np.eye(dim)
        chols_final[j] = np.linalg.cholesky(cov_j)

    def log_q_fn(x_arr: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x_arr, dtype=np.float64))
        lq, _ = _mixture_log_and_score(arr, log_weights, means, chols_final)
        return lq

    # Draw exact i.i.d. samples from the normalized Gaussian mixture
    comp_ids = rng.choice(k, size=n_samples, p=weights)
    samples = np.empty((n_samples, dim), dtype=np.float64)
    for j in range(k):
        mask = comp_ids == j
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        z_out = rng.standard_normal(size=(cnt, dim))
        samples[mask] = means[j][None, :] + z_out @ chols_final[j].T

    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
