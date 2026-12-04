"""Baseline solver for Project 66: Homotopy Bifurcation (T2, Tractable Density).

Baseline: Multi-start Adam optimization + mode deduplication + local Laplace
diagonal Gaussian mixture + exact normalized mixture log_q (zero prior
knowledge of mode count).
"""

from __future__ import annotations

import numpy as np


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def _deduplicate_modes(points: np.ndarray, lps: np.ndarray, tol: float = 0.8) -> np.ndarray:
    order = np.argsort(-lps)
    centers: list[np.ndarray] = []
    for idx in order:
        p = points[idx]
        if all(np.linalg.norm(p - c) > tol for c in centers):
            centers.append(p)
    return np.asarray(centers, dtype=np.float64)


def fit_homotopy_mixture(
    target,
    seed: int = 0,
    n_samples: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Discover modes without prior mode count and return (samples, exact_log_q)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    n_starts = 24
    n_steps = 55
    lr = 0.12

    starts = rng.normal(0.0, 1.8, size=(n_starts, dim))
    endpoints = np.zeros_like(starts)
    end_lps = np.zeros(n_starts, dtype=np.float64)

    for s in range(n_starts):
        x = starts[s].copy()
        m = np.zeros(dim)
        v = np.zeros(dim)
        lp = -np.inf
        for t in range(1, n_steps + 1):
            lp, g = target.value_and_grad(x)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            m_hat = m / (1.0 - 0.9**t)
            v_hat = v / (1.0 - 0.999**t)
            x = x + lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        endpoints[s] = x
        end_lps[s] = lp

    centers = _deduplicate_modes(endpoints, end_lps, tol=0.9)
    k_modes = centers.shape[0]

    # Estimate diagonal scale at each discovered mode
    scales = np.ones((k_modes, dim), dtype=np.float64)
    eps = 1e-3
    for k in range(k_modes):
        c = centers[k]
        for d in range(dim):
            dx = np.zeros(dim)
            dx[d] = eps
            g_p = target.grad_log_prob(c + dx)
            g_m = target.grad_log_prob(c - dx)
            h_dd = -(g_p[d] - g_m[d]) / (2.0 * eps)
            scales[k, d] = 1.0 / np.sqrt(max(float(h_dd), 0.2))

    # Mode weights proportional to Laplace evidence exp(lp + sum(log(scales)))
    center_lps = target.log_prob_batch(centers)
    log_ev = center_lps + np.sum(np.log(scales), axis=-1)
    log_w = log_ev - _logsumexp(log_ev, axis=0)
    weights = np.exp(log_w)
    weights /= np.sum(weights)

    # Draw n_samples from the exact normalized Gaussian mixture
    comp_idx = rng.choice(k_modes, size=n_samples, p=weights)
    z = rng.normal(0.0, 1.0, size=(n_samples, dim))
    samples = centers[comp_idx] + z * scales[comp_idx]

    # Exact normalized mixture log_q(samples)
    diff = samples[:, None, :] - centers[None, :, :]
    norm_sq = np.sum((diff / scales[None, :, :]) ** 2, axis=-1)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - np.sum(np.log(scales), axis=-1)[None, :]
    comp_log_q = np.log(weights)[None, :] + log_norm - 0.5 * norm_sq
    log_q = _logsumexp(comp_log_q, axis=-1)
    return samples, log_q
