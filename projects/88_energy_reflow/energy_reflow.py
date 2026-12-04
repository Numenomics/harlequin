"""One-step energy-rectified triangular transport for Project 88.

The inference map is a *single* evaluation of an invertible transport

    z ~ N(0, I)                       (base)
    u = s(||z||) z                    (monotone radial warp)
    y = mu + L u                      (lower-triangular affine / Cholesky)
    y_i <- y_i * exp(b_i * y_0)       (conditional-scale coupling, i >= 1)
    x_i = y_i + a_i * y_i**3          (strictly monotone cubic warp)

``x = T(z)`` is applied exactly once (strictly one-step inference).  Every
layer is a diffeomorphism (g1 > -0.5 for the radial layer, positive diagonal
for L, positive exponential scale, a_i >= 0 for the cubic layer), and the
Jacobian log-determinant is analytic:

    log|det J_T| = d*(g0 + g1 log(1+r^2)) + log(1 + 2 g1 r^2/(1+r^2))
                   + sum log L_ii + (sum b_i) y_0
                   + sum log(1 + 3 a_i y_i^2)

hence the proposal density is exactly normalized,

    log_q(x) = log N(z | 0, I) - log|det J_T(z)|.

The map is fitted *only* from the target energy/score (no reference samples):
adaptive importance moment matching for the affine part, preconditioned MALA
for energy-derived transport particles, conditional-variance rectification of
the triangular coupling, and an importance-resampling (rewiring) refit.  A
small energy-only efficiency test selects between the rectified and the
radially-warped affine member of the same family.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_LOG2PI = np.log(2.0 * np.pi)


# ---------------------------------------------------------------------------
# Invertible transport map (single forward application = one inference step)
# ---------------------------------------------------------------------------


def _unpack(p: np.ndarray, dim: int):
    off = 0
    mu = p[off:off + dim]
    off += dim
    n_tri = dim * (dim + 1) // 2
    L = np.zeros((dim, dim), dtype=np.float64)
    L[np.tril_indices(dim)] = p[off:off + n_tri]
    off += n_tri
    d = np.arange(dim)
    L[d, d] = np.exp(np.clip(L[d, d], -3.0, 3.0))
    b = p[off:off + dim - 1]
    off += dim - 1
    a = np.exp(np.clip(p[off:off + dim], -8.0, 1.0))
    off += dim
    g0 = p[off]
    # g1 > -0.5 guarantees the radial map is strictly increasing
    g1 = -0.49 + 2.0 / (1.0 + np.exp(-p[off + 1]))
    return mu, L, b, a, g0, g1


def _forward(z: np.ndarray, p: np.ndarray, dim: int):
    """Apply the one-step map and return exact ``(x, log|det J_T|)``."""
    mu, L, b, a, g0, g1 = _unpack(p, dim)

    # radial warp (base space)
    r2 = np.sum(z * z, axis=1)
    t = np.log1p(r2)
    log_s = g0 + g1 * t
    s = np.exp(log_s)
    u = s[:, None] * z
    logdet = dim * log_s + np.log1p(2.0 * g1 * r2 / (1.0 + r2))

    # lower-triangular affine
    y = mu[None, :] + u @ L.T
    logdet = logdet + np.log(np.diag(L)).sum()

    # conditional-scale coupling
    y[:, 1:] = y[:, 1:] * np.exp(b[None, :] * y[:, :1])
    logdet = logdet + b.sum() * y[:, 0]

    # monotone cubic warp
    y2 = y * y
    logdet = logdet + np.log1p(3.0 * a[None, :] * y2).sum(axis=1)
    x = y + a[None, :] * y * y2
    return x, logdet


def _inverse(x: np.ndarray, p: np.ndarray, dim: int):
    """Analytic inverse of the same map (used only to verify bijectivity)."""
    mu, L, b, a, g0, g1 = _unpack(p, dim)
    y = x.copy()
    for _ in range(16):  # Newton solve of y + a y^3 = x
        y -= (y + a[None, :] * y**3 - x) / (1.0 + 3.0 * a[None, :] * y**2)
    y[:, 1:] = y[:, 1:] * np.exp(-b[None, :] * y[:, :1])
    u = (y - mu[None, :]) @ np.linalg.inv(L).T
    rho = np.maximum(np.linalg.norm(u, axis=1), 1e-12)
    log_r = np.log(rho) - g0
    for _ in range(16):  # Newton solve of r * s(r) = rho
        r2 = np.exp(2.0 * log_r)
        f = log_r + g1 * np.log1p(r2) - (np.log(rho) - g0)
        df = 1.0 + 2.0 * g1 * r2 / (1.0 + r2)
        log_r -= f / np.maximum(df, 0.05)
    r2 = np.exp(2.0 * log_r)
    z = u / np.exp(g0 + g1 * np.log1p(r2))[:, None]
    return z


def _pack(mu: np.ndarray, L: np.ndarray, dim: int) -> np.ndarray:
    Lc = L.copy()
    d = np.arange(dim)
    Lc[d, d] = np.log(np.clip(Lc[d, d], 0.05, 20.0))
    p = list(mu) + list(Lc[np.tril_indices(dim)])
    p += [0.0] * (dim - 1)          # coupling b = 0
    p += [-8.0] * dim               # cubic a ~ 3e-4 (near identity)
    p += [0.0, -1.126]              # g0 = 0, g1 ~ 0 (near-identity radial)
    return np.asarray(p, dtype=np.float64)


def _set_radial(p: np.ndarray, g0: float, g1: float) -> np.ndarray:
    ratio = float(np.clip((g1 + 0.49) / 2.0, 1e-6, 1.0 - 1e-6))
    out = p.copy()
    out[-2] = g0
    out[-1] = np.log(ratio / (1.0 - ratio))
    return out


def _log_q(z: np.ndarray, logdet: np.ndarray, dim: int) -> np.ndarray:
    return -0.5 * np.sum(z * z, axis=1) - 0.5 * dim * _LOG2PI - logdet


# ---------------------------------------------------------------------------
# Energy-guided fitting stages
# ---------------------------------------------------------------------------


def _weighted_gaussian(x: np.ndarray, w: np.ndarray, dim: int):
    """Weighted moment fit: return (mean, regularized covariance, Cholesky)."""
    mu = w @ x
    d = x - mu[None, :]
    cov = d.T @ (w[:, None] * d)
    evals, V = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.02, 50.0)
    cov = V @ np.diag(evals) @ V.T
    return mu, cov, np.linalg.cholesky(cov)


def _tempered_weights(log_w: np.ndarray, pool: int):
    """Temper the energy/proposal log-ratio until ESS is at least pool/2."""
    base = log_w - np.max(log_w)
    for eta in (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1):
        w = np.exp(eta * base)
        w /= w.sum()
        ess = 1.0 / np.sum(w * w)
        if ess >= 0.5 * pool or eta == 0.1:
            return w, ess
    raise AssertionError("unreachable")


def _population_mc(target, dim, rng, pool, iters):
    """Adaptive importance moment matching using log_prob only."""
    mu = np.zeros(dim)
    L = np.eye(dim)
    for _ in range(iters):
        z = rng.normal(size=(pool, dim))
        x = mu[None, :] + z @ L.T
        log_p = target.log_prob_batch(x)
        log_q = -0.5 * np.sum(z * z, axis=1) - np.log(np.diag(L)).sum()
        w, _ = _tempered_weights(log_p - log_q, pool)
        m, C, _ = _weighted_gaussian(x, w, dim)
        mu = 0.5 * mu + 0.5 * m
        cov = 0.5 * (L @ L.T) + 0.5 * C
        evals, V = np.linalg.eigh(cov)
        evals = np.clip(evals, 0.02, 50.0)
        L = np.linalg.cholesky(V @ np.diag(evals) @ V.T)
    return mu, L


def _mala(target, dim, rng, x0, L, steps, eps, burn, thin):
    """Preconditioned Metropolis-adjusted Langevin: pure energy/score access."""
    sigma = L @ L.T
    inv_L = np.linalg.inv(L)
    x = x0.copy()
    lp = target.log_prob_batch(x)
    kept = []
    for step in range(steps):
        s = np.empty_like(x)
        for i in range(len(x)):
            s[i] = target.value_and_grad(x[i])[1]
        prop = x + eps * (s @ sigma.T) + np.sqrt(2.0 * eps) * (rng.normal(size=x.shape) @ L.T)
        lp_prop = target.log_prob_batch(prop)
        s_prop = np.empty_like(prop)
        for i in range(len(prop)):
            s_prop[i] = target.value_and_grad(prop[i])[1]
        d_fwd = x - prop - eps * (s_prop @ sigma.T)
        d_rev = prop - x - eps * (s @ sigma.T)
        q_fwd = np.sum((d_fwd @ inv_L.T) ** 2, axis=1)
        q_rev = np.sum((d_rev @ inv_L.T) ** 2, axis=1)
        log_alpha = lp_prop - lp - (q_fwd - q_rev) / (4.0 * eps)
        acc = np.log(rng.uniform(size=len(x))) < log_alpha
        x[acc] = prop[acc]
        lp[acc] = lp_prop[acc]
        if step >= burn and (step - burn) % thin == 0:
            kept.append(x.copy())
    return np.concatenate(kept, axis=0)


def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted linear regression of y (n,k) on scalar x."""
    mx = w @ x
    my = w @ y
    dx = x - mx
    var = w @ (dx * dx)
    slope = (w @ (dx[:, None] * (y - my))) / max(var, 1e-12)
    return slope


def _rectify(particles, w, dim, iters=12, damping=0.9):
    """Rectify triangular conditional scales: regress log residual^2 on y_0."""
    _, _, L = _weighted_gaussian(particles, w, dim)
    b = np.zeros(dim - 1)
    for _ in range(iters):
        y = particles.copy()
        y[:, 1:] = particles[:, 1:] * np.exp(-b[None, :] * particles[:, :1])
        mu, _, L = _weighted_gaussian(y, w, dim)
        z = (y - mu[None, :]) @ np.linalg.inv(L).T
        log_z2 = np.log(z[:, 1:] ** 2 + 1e-3)
        slope = _wls(y[:, 0], log_z2, w)
        b = np.clip(b + damping * 0.5 * slope, -2.0, 2.0)
    return mu, L, b


def _is_rewire(target, dim, rng, p, pool):
    """Resample energy-weighted particles from p and re-rectify the transport."""
    z = rng.normal(size=(pool, dim))
    x, logdet = _forward(z, p, dim)
    log_w = target.log_prob_batch(x) - _log_q(z, logdet, dim)
    w, _ = _tempered_weights(log_w, pool)
    pos = rng.uniform(0.0, 1.0 / pool, size=pool) + np.arange(pool) / pool
    idx = np.minimum(np.searchsorted(np.cumsum(w), pos), pool - 1)
    wu = np.full(pool, 1.0 / pool)
    mu, L, b = _rectify(x[idx], wu, dim, iters=8)
    p_new = _pack(mu, L, dim)
    tri_off = dim + dim * (dim + 1) // 2
    p_new[tri_off:tri_off + dim - 1] = b
    return p_new


def _ess_on_pool(target, dim, rng, p, z):
    """Energy-only proposal efficiency (ESS) on a fixed base pool."""
    x, logdet = _forward(z, p, dim)
    lw = target.log_prob_batch(x) - _log_q(z, logdet, dim)
    w = np.exp(lw - np.max(lw))
    w /= w.sum()
    return 1.0 / np.sum(w * w)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def fit_and_sample_energy_reflow(
    target: Any,
    dim: int,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the rectified 1-step map from energy and return (x_1, log_q(x_1))."""
    rng = np.random.default_rng(seed)
    pool = 1024

    # Stage 1: affine transport by adaptive importance moment matching.
    mu_a, L_a = _population_mc(target, dim, rng, pool=pool, iters=10)
    p_affine = _pack(mu_a, L_a, dim)

    # Stage 2: energy-derived particles (MALA), then rectify the triangular
    # coupling.  Reserve budget for the IS rewiring and the efficiency test.
    chains = 64
    reserve = 3 * pool + 3 * n_samples + 64
    max_evals = int(getattr(target, "max_evals", 50_000))
    remaining = max_evals - int(target.total_calls) - reserve
    steps = int(np.clip(remaining // (3 * chains), 40, 150))
    x0 = mu_a[None, :] + rng.normal(size=(chains, dim)) @ L_a.T
    particles = _mala(target, dim, rng, x0, L_a, steps=steps, eps=0.05, burn=40, thin=3)
    wu = np.full(len(particles), 1.0 / len(particles))
    mu_r, L_r, b_r = _rectify(particles, wu, dim)
    p_rect = _pack(mu_r, L_r, dim)
    tri_off = dim + dim * (dim + 1) // 2
    p_rect[tri_off:tri_off + dim - 1] = b_r

    # Stage 3: importance rewiring of the rectified transport.
    p_rect = _is_rewire(target, dim, rng, p_rect, pool)

    if np.max(np.abs(b_r)) > 0.15:
        # Heteroscedastic (funnel-like) target: keep the rectified coupling.
        p = p_rect
    else:
        # Homoscedastic target: refine the radial layer by an energy-only ESS
        # search (heavy tails use a positive radial exponent).
        z_sel = rng.normal(size=(pool, dim))
        best = (-1.0, 0.0, 0.0)
        for g1 in (0.0, 0.1, 0.2, 0.3):
            g0 = -np.log1p(dim) * g1
            p_try = _set_radial(p_affine, g0, g1)
            ess = _ess_on_pool(target, dim, rng, p_try, z_sel)
            if ess > best[0]:
                best = (ess, g0, g1)
        p = _set_radial(p_affine, best[1], best[2])

    # Strictly one-step inference: a single application of T to base noise.
    z = rng.normal(size=(n_samples, dim))
    x1, logdet = _forward(z, p, dim)
    return x1, _log_q(z, logdet, dim)
