"""Baseline triangular transport map: Diagonal-plus-linear Gaussian affine map.

Parameterizes an invertible lower-triangular affine map T(z) = mu + L z,
where L = tril(W, -1) + diag(exp(log_diag)), trained via stochastic ELBO
minimization with Adam using analytical chain-rule gradients.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


def fit_and_sample(
    counted_target,
    dim: int,
    seed: int = 0,
    n_samples: int = 512,
    n_steps: int = 80,
    batch_size: int = 16,
    lr: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    """Fit an affine triangular transport map and draw (samples, log_q).

    Returns:
        samples: ``(n_samples, dim)`` float64 array.
        log_q: ``(n_samples,)`` float64 array of exact pushforward log-densities.
        map_fn: Callable ``z -> T(z)`` for a single vector ``z`` of shape ``(dim,)``.
        log_det_fn: Callable ``z -> log |det J_T(z)|`` for a single vector ``z``.
    """
    rng = np.random.default_rng(seed)
    mu = np.zeros((dim,), dtype=np.float64)
    raw_tril = np.zeros((dim, dim), dtype=np.float64)
    log_diag = np.zeros((dim,), dtype=np.float64)

    # Adam moments
    m_mu = np.zeros_like(mu)
    v_mu = np.zeros_like(mu)
    m_tril = np.zeros_like(raw_tril)
    v_tril = np.zeros_like(raw_tril)
    m_ld = np.zeros_like(log_diag)
    v_ld = np.zeros_like(log_diag)

    tril_mask = np.tril(np.ones((dim, dim), dtype=np.float64), k=-1)
    b1, b2, eps = 0.9, 0.999, 1e-8

    for step in range(1, n_steps + 1):
        diag = np.exp(np.clip(log_diag, -6.0, 4.0))
        L = raw_tril * tril_mask + np.diag(diag)

        z_batch = rng.normal(size=(batch_size, dim))
        x_batch = mu[None, :] + z_batch @ L.T

        g_x_batch = np.empty((batch_size, dim), dtype=np.float64)
        for i in range(batch_size):
            _, gx = counted_target.value_and_grad(jnp.asarray(x_batch[i], dtype=jnp.float64))
            g_x_batch[i] = np.nan_to_num(np.asarray(gx, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        # Ascent gradients for ELBO = E[log p(mu + L z)] + sum(log_diag)
        g_mu = np.clip(np.mean(g_x_batch, axis=0), -10.0, 10.0)
        g_L = (g_x_batch.T @ z_batch) / batch_size
        g_tril = np.clip(g_L * tril_mask, -10.0, 10.0)
        g_ld = np.clip(np.diag(g_L) * diag + 1.0, -10.0, 10.0)

        m_mu = b1 * m_mu + (1.0 - b1) * g_mu
        v_mu = b2 * v_mu + (1.0 - b2) * (g_mu ** 2)
        m_tril = b1 * m_tril + (1.0 - b1) * g_tril
        v_tril = b2 * v_tril + (1.0 - b2) * (g_tril ** 2)
        m_ld = b1 * m_ld + (1.0 - b1) * g_ld
        v_ld = b2 * v_ld + (1.0 - b2) * (g_ld ** 2)

        mu += lr * (m_mu / (1.0 - b1 ** step)) / (np.sqrt(v_mu / (1.0 - b2 ** step)) + eps)
        raw_tril += lr * (m_tril / (1.0 - b1 ** step)) / (np.sqrt(v_tril / (1.0 - b2 ** step)) + eps)
        log_diag = np.clip(
            log_diag + lr * (m_ld / (1.0 - b1 ** step)) / (np.sqrt(v_ld / (1.0 - b2 ** step)) + eps),
            -6.0,
            4.0,
        )

    diag_f = np.exp(log_diag)
    L_f = raw_tril * tril_mask + np.diag(diag_f)
    log_det_f = float(np.sum(log_diag))

    z_draw = rng.normal(size=(n_samples, dim))
    samples = mu[None, :] + z_draw @ L_f.T
    log_pz = -0.5 * np.sum(z_draw ** 2, axis=-1) - 0.5 * dim * np.log(2.0 * np.pi)
    log_q = log_pz - log_det_f

    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    L_j = jnp.asarray(L_f, dtype=jnp.float64)
    ld_j = jnp.asarray(log_det_f, dtype=jnp.float64)

    def map_fn(z: jax.Array) -> jax.Array:
        return mu_j + L_j @ z

    def log_det_fn(z: jax.Array) -> jax.Array:
        return ld_j + 0.0 * jnp.sum(z)

    return samples, log_q, map_fn, log_det_fn
