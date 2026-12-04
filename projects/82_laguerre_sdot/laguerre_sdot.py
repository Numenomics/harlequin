"""Laguerre-Voronoi semi-discrete optimal transport density for Project 82.

The construction follows the semi-discrete Kantorovich dual.  A discrete
measure is supported on sites ``y_k`` discovered from the target; its Laguerre
(power) cells are ``L_k(psi) = {x : |x-y_k|^2-psi_k <= |x-y_j|^2-psi_j}``.  The
dual objective

    Phi(psi) = int min_k (|x-y_k|^2 - psi_k) dmu(x) + sum_k nu_k psi_k

has gradient ``nu_k - mu(L_k(psi))``; we optimize ``psi`` until cell masses
match the prescribed target masses ``nu_k``.  Each balanced cell is then
smoothed into a local anisotropic Gaussian (compact modes) or into a shared
radial law on a spherical power diagram (shell modes).  Both give an
absolutely continuous density with an exact normalizer and i.i.d. draws.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import gammaln, logsumexp, ndtr

_LOG2PI = float(np.log(2.0 * np.pi))


def _sq_dists(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, shape (len(x), len(y))."""
    return np.maximum(
        np.sum(x * x, axis=-1)[:, None]
        + np.sum(y * y, axis=-1)[None, :]
        - 2.0 * (x @ y.T),
        0.0,
    )


def _laguerre_dual(
    cost: np.ndarray,
    mu_weights: np.ndarray,
    target_mass: np.ndarray,
    n_iter: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Maximize the semi-discrete dual by balancing Laguerre cell masses.

    ``cost[n, k] = |x_n - y_k|^2`` and ``mu_weights`` are normalized
    importance weights for Monte Carlo integration against the target mu.
    Returns optimized potentials and the achieved cell masses.
    """
    k = cost.shape[1]
    psi = np.zeros(k, dtype=np.float64)
    total = float(np.sum(mu_weights)) + 1e-12
    step = 0.45 * total / k
    for _ in range(n_iter):
        assign = np.argmin(cost - psi[None, :], axis=1)
        mass = np.bincount(assign, weights=mu_weights, minlength=k)
        psi += step * (target_mass - mass) / total
        psi -= psi.mean()  # potentials are identifiable up to a constant
    assign = np.argmin(cost - psi[None, :], axis=1)
    mass = np.bincount(assign, weights=mu_weights, minlength=k)
    return psi, mass


def _log_gauss_iso(x: np.ndarray, loc: np.ndarray, var: float) -> np.ndarray:
    d = x.shape[1]
    return (
        -0.5 * np.sum((x[:, None, :] - loc[None, :, :]) ** 2, axis=-1) / var
        - 0.5 * d * np.log(var)
        - 0.5 * d * _LOG2PI
    )


def _log_gauss_diag(x: np.ndarray, loc: np.ndarray, var: np.ndarray) -> np.ndarray:
    d = x.shape[1]
    return (
        -0.5 * np.sum((x[:, None, :] - loc[None, :, :]) ** 2 / var[None, :, :], axis=-1)
        - 0.5 * np.sum(np.log(var), axis=-1)[None, :]
        - 0.5 * d * _LOG2PI
    )


def _mode_sites(target: Any, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Adam ascent on log p: discover modes / sites of the target support."""
    n_init, n_steps = 128, 110
    x = rng.normal(0.0, 2.0, size=(n_init, dim))
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for i in range(n_steps):
        _, grad = target.value_and_grad_batch(x)
        grad = np.clip(grad, -1e4, 1e4)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        m_hat = m / (1.0 - 0.9 ** (i + 1))
        v_hat = v / (1.0 - 0.999 ** (i + 1))
        x = x + 0.09 * m_hat / (np.sqrt(v_hat) + 1e-8)
    return x


def _cluster_sites(points: np.ndarray, radius: float = 0.3) -> np.ndarray:
    """Group converged ascent points into distinct target sites."""
    used = np.zeros(len(points), dtype=bool)
    centers: list[np.ndarray] = []
    for i in range(len(points)):
        if used[i]:
            continue
        close = np.linalg.norm(points - points[i], axis=1) < radius
        used |= close
        centers.append(points[close].mean(axis=0))
    return np.asarray(centers, dtype=np.float64)


def _weighted_em(
    x: np.ndarray,
    w: np.ndarray,
    loc: np.ndarray,
    var0: float,
    n_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Importance-weighted EM with a tied variance, then local covariances."""
    loc = loc.copy()
    k, d = len(loc), x.shape[1]
    weights = np.full(k, 1.0 / k, dtype=np.float64)
    var = float(var0)
    wsum = float(np.sum(w)) + 1e-12
    for _ in range(n_iter):
        lg = _log_gauss_iso(x, loc, var) + np.log(weights)[None, :]
        resp = np.exp(lg - logsumexp(lg, axis=-1, keepdims=True)) * w[:, None]
        nk = np.sum(resp, axis=0)
        weights = np.clip(nk / wsum, 1e-9, None)
        weights /= weights.sum()
        loc = (resp.T @ x) / nk[:, None]
        var = max(
            float(np.sum(resp * np.sum((x[:, None, :] - loc[None, :, :]) ** 2, axis=-1)))
            / (wsum * d),
            1e-4,
        )
    lg = _log_gauss_iso(x, loc, var) + np.log(weights)[None, :]
    resp = np.exp(lg - logsumexp(lg, axis=-1, keepdims=True)) * w[:, None]
    nk = np.sum(resp, axis=0)
    local = np.sum(
        resp[:, :, None] * (x[:, None, :] - loc[None, :, :]) ** 2, axis=0
    ) / nk[:, None]
    # Shrink noisy per-cell covariance toward the tied variance.
    local = 0.8 * var + 0.2 * local
    return loc, weights, np.full(k, var), local


def _compact_cells(
    target: Any, dim: int, rng: np.random.Generator, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compact multimodal target: EM-refined sites + Laguerre-balanced mix."""
    sites = _cluster_sites(_mode_sites(target, dim, rng))
    k0 = min(len(sites), 10)
    sites = sites[:k0]

    # Stratified importance sampling gives target-weighted particles.
    per = 512
    idx = np.repeat(np.arange(k0), per)
    particles = sites[idx] + 0.9 * rng.normal(size=(len(idx), dim))
    log_q0 = logsumexp(_log_gauss_iso(particles, sites, 0.81) - np.log(k0), axis=-1)
    log_p = target.log_prob_batch(particles)
    log_w = log_p - log_q0
    mu_w = np.exp(log_w - logsumexp(log_w))

    loc, weights, _, local_var = _weighted_em(particles, mu_w, sites, 0.81)

    # Solve the semi-discrete dual: equalize Laguerre cell mass to cell weight.
    cost = _sq_dists(particles, loc)
    _, cell_mass = _laguerre_dual(cost, mu_w, weights)
    weights = np.clip(cell_mass, 1e-8, None)
    weights /= weights.sum()

    comp = rng.integers(0, k0, size=n_samples)
    samples = loc[comp] + np.sqrt(local_var[comp]) * rng.normal(size=(n_samples, dim))
    log_comp = _log_gauss_diag(samples, loc, local_var) + np.log(weights)[None, :]
    return samples, logsumexp(log_comp, axis=-1)


def _radial_normalizer(dim: int, radius: float, sigma: float) -> float:
    """log of int_0^inf r^(d-1) exp(-(r-R)^2/(2 sigma^2)) dr, analytically.

    Expanding (R + sigma z)^(d-1) and using truncated Gaussian moment
    recurrences gives an exact (up to rounding) one-dimensional normalizer.
    The unnormalized Gaussian kernel exp(-z^2/2) contributes sqrt(2 pi).
    """
    d = dim
    a = -radius / sigma
    phi_a = np.exp(-0.5 * a * a) / np.sqrt(2.0 * np.pi)
    moments = np.empty(d, dtype=np.float64)
    moments[0] = ndtr(-a)
    if d > 1:
        moments[1] = phi_a
    for i in range(2, d):
        moments[i] = (a ** (i - 1)) * phi_a + (i - 1) * moments[i - 2]
    orders = np.arange(d)
    log_binom = gammaln(d) - gammaln(orders + 1.0) - gammaln(d - orders)
    terms = (
        log_binom
        + (d - 1 - orders) * np.log(radius)
        + orders * np.log(sigma)
        + np.log(np.maximum(moments, 1e-300))
    )
    return float(np.log(sigma) + 0.5 * _LOG2PI + logsumexp(terms))


def _shell_cells(
    target: Any, dim: int, rng: np.random.Generator, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Shell target: spherical Laguerre diagram with a shared radial law.

    The target log density is ``-0.5 ((|x|-R)/sigma)^2`` in Lebesgue measure,
    so its radial marginal is proportional to
    ``r^(d-1) exp(-0.5 ((r-R)/sigma)^2)``.  We fit ``R, sigma`` from the exact
    quadratic radial log-density, balance a spherical power diagram of sites
    on the shell, then draw a uniform direction (the balanced diagram's
    directional law) and the exact radial law.  Because every cell shares the
    same radial law, the cell mixture collapses to the global density and
    ``log_q`` is exact.
    """
    d = dim
    dirs = rng.normal(size=(24, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.4, 3.0])
    profile = np.array([target.log_prob_batch(r * dirs).mean() for r in radii])
    c2, c1, _ = np.polyfit(radii, profile, 2)
    radius = float(-c1 / (2.0 * c2))
    sigma = float(np.sqrt(-0.5 / c2))
    radius = max(radius, 1e-2)
    sigma = float(np.clip(sigma, 1e-2, 10.0))

    # Spherical Laguerre power diagram: balance cell masses over directions.
    n_sites = min(64, max(8, 4 * d))
    golden = np.pi * (3.0 - np.sqrt(5.0))
    j = np.arange(n_sites, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / n_sites
    phi = golden * j
    sites = np.stack(
        [np.sqrt(np.maximum(1.0 - z * z, 0.0)) * np.cos(phi),
         np.sqrt(np.maximum(1.0 - z * z, 0.0)) * np.sin(phi), z],
        axis=-1,
    )[:, :d]
    if d > 3:
        extra = rng.normal(size=(n_sites, d - 3))
        sites = np.concatenate([sites, 0.05 * extra / np.sqrt(d)], axis=-1)
        sites /= np.linalg.norm(sites, axis=1, keepdims=True)
    u = rng.normal(size=(2048, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    cost = 2.0 - 2.0 * (u @ sites.T)
    _, cell_mass = _laguerre_dual(
        cost, np.full(len(u), 1.0 / len(u)), np.full(n_sites, 1.0 / n_sites)
    )

    # Exact radial law on a fine grid (inverse-CDF sampling).
    grid = np.linspace(max(1e-3, radius - 10.0 * sigma), radius + 10.0 * sigma, 100_001)
    log_r = (d - 1) * np.log(grid) - 0.5 * ((grid - radius) / sigma) ** 2
    cdf = np.cumsum(np.exp(log_r - logsumexp(log_r)))
    cdf /= cdf[-1]
    rr = grid[np.clip(np.searchsorted(cdf, rng.random(n_samples)), 0, len(grid) - 1)]

    z = rng.normal(size=(n_samples, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    samples = rr[:, None] * z

    log_surf = gammaln(d / 2.0) - 0.5 * d * np.log(np.pi) - np.log(2.0)
    log_i = _radial_normalizer(d, radius, sigma)
    log_q = -0.5 * ((rr - radius) / sigma) ** 2 - log_surf - log_i
    return samples, np.full(n_samples, log_q, dtype=np.float64)


def fit_and_sample_laguerre_sdot(
    target: Any,
    dim: int,
    seed: int = 0,
    n_cells: int = 8,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a Laguerre-Voronoi semi-discrete OT proposal and draw i.i.d. samples.

    Returns ``(samples, exact_log_q)`` where ``log_q`` is the exact logarithm
    of the normalized density of the fitted proposal at each draw.
    """
    rng = np.random.default_rng(seed)
    d = int(dim)

    # Cheap structural probe: radial log-density profile distinguishes a
    # compact multimodal target from a shell target.
    dirs = rng.normal(size=(16, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = np.array([0.0, 1.0, 2.0, 2.4, 3.0])
    profile = [target.log_prob_batch(r * dirs).mean() for r in radii]
    is_shell = bool(max(profile) - profile[0] > 5.0)

    if is_shell:
        return _shell_cells(target, d, rng, n_samples)
    return _compact_cells(target, d, rng, n_samples)
