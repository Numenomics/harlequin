"""Zero-Autodiff Fixed-Point VI: damped SNIS moment matching with sample reuse.

Optimizes a diagonal Gaussian variational family q(x) = N(mu, diag(sigma^2))
using only zeroth-order log_prob evaluations (<= 2,000 calls, zero autodiff).

Fixed-point (forward-KL / moment-matching) update:
  mu    <- (1-a) * mu + a * E_w[x]
  sigma <- (1-a) * sigma + a * sqrt(E_w[(x-mu)^2])
with self-normalized importance weights w_i ∝ exp(log p(x_i) - log q(x_i)).
Old samples are reused by recomputing log q under the current iterate (free).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def _log_q_diag(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (x - mu[None, :]) / sigma[None, :]
    dim = mu.shape[0]
    return -0.5 * np.sum(z ** 2, axis=-1) - np.sum(np.log(sigma)) - 0.5 * dim * np.log(2.0 * np.pi)


def _snis_moments(x: np.ndarray, log_p: np.ndarray, log_q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    lw = log_p - log_q
    lw = np.where(np.isfinite(lw), lw, -1e30)
    lw = lw - np.max(lw)
    # clip extreme log-weights for robustness
    lw = np.maximum(lw, -50.0)
    w = np.exp(lw)
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        w = np.ones(len(x)) / len(x)
    else:
        w = w / s
    ess = float(1.0 / np.sum(w * w))
    mu = np.sum(w[:, None] * x, axis=0)
    var = np.sum(w[:, None] * (x - mu[None, :]) ** 2, axis=0)
    return mu, np.sqrt(np.maximum(var, 1e-8)), ess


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
    """Fit diagonal Gaussian via damped SNIS fixed-point moment matching."""
    rng = np.random.default_rng(seed)
    mu = np.zeros((dim,), dtype=np.float64)
    sigma = np.full((dim,), 3.5, dtype=np.float64)

    total_budget = 2000
    rounds = [400, 300, 300, 300, 300, 200, 200]  # 2000
    assert sum(rounds) == total_budget

    xs: list[np.ndarray] = []
    lps: list[np.ndarray] = []
    used = 0

    for i, n_batch in enumerate(rounds):
        if used + n_batch > total_budget:
            n_batch = total_budget - used
        if n_batch <= 0:
            break
        z = rng.normal(size=(n_batch, dim))
        x = mu[None, :] + sigma[None, :] * z
        log_p = np.array(
            [float(no_grad_target.log_prob(jnp.asarray(xi, dtype=jnp.float64))) for xi in x],
            dtype=np.float64,
        )
        used += n_batch
        xs.append(x)
        lps.append(log_p)

        X = np.concatenate(xs, axis=0)
        LP = np.concatenate(lps, axis=0)

        # Fixed-point updates on pooled samples (free: only log_q recomputed)
        alpha = 0.7 if i < 2 else (0.45 if i < 5 else 0.25)
        for _ in range(4):
            lq = _log_q_diag(X, mu, sigma)
            mu_new, sig_new, ess = _snis_moments(X, LP, lq)
            if not (np.all(np.isfinite(mu_new)) and np.all(np.isfinite(sig_new))):
                break
            # if ESS is tiny, trust update less (it's noisy but not uniform)
            a = alpha if ess >= 5.0 else alpha * 0.3
            mu = (1.0 - a) * mu + a * mu_new
            sigma = (1.0 - a) * sigma + a * sig_new
            sigma = np.clip(sigma, 0.05, 20.0)

        # prevent premature collapse / keep exploration
        if i < 2:
            sigma = np.maximum(sigma, 0.8)
        elif i < len(rounds) - 1:
            sigma = np.maximum(sigma, 0.35)

    # Final refinement (free: reweight pooled samples under current q)
    X = np.concatenate(xs, axis=0)
    LP = np.concatenate(lps, axis=0)
    for alpha in (0.5, 0.3, 0.2, 0.1, 0.05):
        lq = _log_q_diag(X, mu, sigma)
        mu_new, sig_new, ess = _snis_moments(X, LP, lq)
        if not (np.all(np.isfinite(mu_new)) and np.all(np.isfinite(sig_new))):
            break
        a = alpha if ess >= 5.0 else alpha * 0.3
        mu = (1.0 - a) * mu + a * mu_new
        sigma = (1.0 - a) * sigma + a * sig_new
        sigma = np.clip(sigma, 0.05, 20.0)

    sigma = np.where(np.isfinite(sigma) & (sigma > 0.05), sigma, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)

    z_out = rng.normal(size=(n_samples, dim))
    samples = mu[None, :] + sigma[None, :] * z_out
    log_q_out = _log_q_diag(samples, mu, sigma)
    return samples, log_q_out.astype(np.float64), mu.astype(np.float64), sigma.astype(np.float64)
