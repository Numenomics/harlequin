"""Zero-Autodiff Fixed-Point VI: balance-heuristic MIS moment matching.

Optimizes a diagonal Gaussian variational family q(x) = N(mu, diag(sigma^2))
using only zeroth-order log_prob evaluations (<= 2,000 calls, zero autodiff).

Each round r draws n_r antithetic samples from a diagonal proposal q_r
(defensive Student-t in early exploration rounds, Gaussian in refinement
rounds) and pools all samples X = union_{j=0..r} X_j with exact
balance-heuristic Multiple Importance Sampling (MIS) weights:

    log q_mix(x) = logsumexp_j ( log(n_j / N_tot) + log q_j(x) )
    log w(x)     = beta_r * (log p(x) - log q_mix(x))

with tempering beta_r increasing to 1.0 in refinement rounds. The forward-KL
fixed-point update matches the MIS-weighted mean and marginal standard
deviations, using Ionides-style upper log-weight truncation to prevent a
single extreme draw from collapsing ESS.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp


def _log_q_gauss(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (x - mu[None, :]) / sigma[None, :]
    dim = mu.shape[0]
    return -0.5 * np.sum(z**2, axis=-1) - np.sum(np.log(sigma)) - 0.5 * dim * np.log(2.0 * np.pi)


def _log_q_student(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray, nu: float) -> np.ndarray:
    z = (x - mu[None, :]) / sigma[None, :]
    dim = mu.shape[0]
    r2 = np.sum(z**2, axis=-1)
    log_c = gammaln(0.5 * (nu + dim)) - gammaln(0.5 * nu) - 0.5 * dim * np.log(nu * np.pi)
    return log_c - np.sum(np.log(sigma)) - 0.5 * (nu + dim) * np.log1p(r2 / nu)


def _log_q_proposal(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray, nu: float | None) -> np.ndarray:
    if nu is None:
        return _log_q_gauss(x, mu, sigma)
    return _log_q_student(x, mu, sigma, nu)


def _log_q_mix(
    x: np.ndarray,
    proposals: list[tuple[np.ndarray, np.ndarray, float | None, int]],
) -> np.ndarray:
    """Exact balance-heuristic MIS mixture log-density over all past proposals."""
    n_tot = float(sum(n for _, _, _, n in proposals))
    comps = np.empty((len(proposals), x.shape[0]), dtype=np.float64)
    for r, (mu_r, sig_r, nu_r, n_r) in enumerate(proposals):
        comps[r] = np.log(n_r / n_tot) + _log_q_proposal(x, mu_r, sig_r, nu_r)
    return logsumexp(comps, axis=0)


def _mis_moments(
    x: np.ndarray,
    log_p: np.ndarray,
    log_q_mix: np.ndarray,
    beta: float = 1.0,
    trunc_q: float = 0.98,
    trunc_margin: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute (MIS mean, MIS std, ESS) with upper log-weight truncation."""
    lw = beta * (log_p - log_q_mix)
    valid = np.isfinite(lw)
    if not np.any(valid):
        return np.mean(x, axis=0), np.std(x, axis=0) + 1e-3, 1.0

    lw = np.where(valid, lw, -1e30)
    if np.sum(valid) >= 20:
        q_hi = float(np.quantile(lw[valid], trunc_q))
        lw = np.minimum(lw, q_hi + trunc_margin)

    lw = lw - np.max(lw)
    w = np.exp(lw)
    s = float(np.sum(w))
    if not np.isfinite(s) or s <= 0.0:
        w = np.ones(len(x), dtype=np.float64) / len(x)
    else:
        w = w / s

    ess = float(1.0 / np.maximum(np.sum(w * w), 1e-300))
    mu = np.sum(w[:, None] * x, axis=0)
    var = np.sum(w[:, None] * (x - mu[None, :]) ** 2, axis=0)
    return mu, np.sqrt(np.maximum(var, 1e-6)), ess


def _antithetic_draws(rng: np.random.Generator, n: int, dim: int, nu: float | None) -> np.ndarray:
    half = n // 2
    z_half = rng.standard_normal((half, dim))
    if nu is not None:
        chi = rng.chisquare(nu, size=(half, 1))
        z_half = z_half / np.sqrt(chi / nu)
    z = np.concatenate([z_half, -z_half], axis=0)
    if n % 2 == 1:
        extra = rng.standard_normal((1, dim))
        if nu is not None:
            extra = extra / np.sqrt(rng.chisquare(nu, size=(1, 1)) / nu)
        z = np.concatenate([z, extra], axis=0)
    return z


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
    """Fit diagonal Gaussian via exact balance-heuristic MIS fixed-point updates."""
    rng = np.random.default_rng(seed)
    mu = np.zeros((dim,), dtype=np.float64)
    sigma = np.full((dim,), 3.2, dtype=np.float64)

    total_budget = 2000
    # (batch_size, proposal_nu, tempering_beta, damping_alpha)
    schedule: list[tuple[int, float | None, float, float]] = [
        (350, 5.0, 0.5, 0.70),
        (300, 6.0, 0.8, 0.75),
        (250, None, 1.0, 0.80),
        (250, None, 1.0, 0.85),
        (250, None, 1.0, 0.90),
        (200, None, 1.0, 0.90),
        (200, None, 1.0, 0.95),
        (200, None, 1.0, 1.00),
    ]
    assert sum(s[0] for s in schedule) == total_budget

    xs: list[np.ndarray] = []
    lps: list[np.ndarray] = []
    proposals: list[tuple[np.ndarray, np.ndarray, float | None, int]] = []
    used = 0

    for i, (n_batch, nu_r, beta_r, alpha_r) in enumerate(schedule):
        if used + n_batch > total_budget:
            n_batch = total_budget - used
        if n_batch <= 0:
            break

        z = _antithetic_draws(rng, n_batch, dim, nu_r)
        prop_mu = mu.copy()
        prop_sig = sigma.copy()
        x = prop_mu[None, :] + prop_sig[None, :] * z

        log_p = np.array(
            [float(no_grad_target.log_prob(jnp.asarray(xi, dtype=jnp.float64))) for xi in x],
            dtype=np.float64,
        )
        used += n_batch
        xs.append(x)
        lps.append(log_p)
        proposals.append((prop_mu, prop_sig, nu_r, n_batch))

        X = np.concatenate(xs, axis=0)
        LP = np.concatenate(lps, axis=0)
        lq_mix = _log_q_mix(X, proposals)

        # Single exact balance-heuristic MIS moment update per round
        mu_new, sig_new, ess = _mis_moments(X, LP, lq_mix, beta=beta_r)
        if np.all(np.isfinite(mu_new)) and np.all(np.isfinite(sig_new)):
            a = alpha_r if ess >= 10.0 else alpha_r * 0.45
            mu = (1.0 - a) * mu + a * mu_new
            sigma = (1.0 - a) * sigma + a * sig_new
            sigma = np.clip(sigma, 0.05, 20.0)

        if i < 2:
            sigma = np.maximum(sigma, 0.6)
        elif i < len(schedule) - 1:
            sigma = np.maximum(sigma, 0.25)

    sigma = np.where(np.isfinite(sigma) & (sigma > 0.05), sigma, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)

    z_out = _antithetic_draws(rng, n_samples, dim, None)
    samples = mu[None, :] + sigma[None, :] * z_out
    log_q_out = _log_q_gauss(samples, mu, sigma)
    return samples, log_q_out.astype(np.float64), mu.astype(np.float64), sigma.astype(np.float64)
