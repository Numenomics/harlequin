"""Laguerre-Voronoi semi-discrete optimal transport density for Project 82.

Constructs a unified, target-agnostic tractable density using a semi-discrete
optimal transport (SDOT) Laguerre power diagram:

1. Multi-start Adam ascent discovers high-density regions of the target support;
   farthest-point filtering selects K Laguerre sites ``y_1, ..., y_K``.
2. A defensive isotropic mixture around the sites yields target-weighted
   quadrature particles ``(x_n, mu_n)``.
3. Subgradient ascent maximizes the concave Kantorovich semi-discrete dual

       Phi(psi) = sum_n mu_n min_k (|x_n - y_k|^2 - psi_k) + sum_k nu_k psi_k

   so each Laguerre cell ``L_k(psi) = {x : |x - y_k|^2 - psi_k <= |x - y_j|^2 - psi_j}``
   balances its target probability share ``nu_k = 1 / K``.
4. Each Laguerre cell is fitted with its empirical cell mass ``w_k = mu(L_k(psi))``,
   barycenter ``m_k``, and full anisotropic covariance ``Sigma_k``. One adaptive
   refinement round draws from the inflated cell mixture, updates sites to cell
   barycenters, re-solves the Kantorovich dual, and refits cell covariances.

Final samples are drawn from the exact cell-weighted Gaussian mixture using
``rng.choice(K, p=weights)`` so ``log_q`` is strictly normalized and exact.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp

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
    n_iter: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maximize the semi-discrete Kantorovich dual for Laguerre potentials psi.

    ``cost[n, k] = |x_n - y_k|^2`` and ``mu_weights`` are normalized target
    importance weights summing to 1. Returns ``(psi, assign, cell_mass)``.
    """
    k = cost.shape[1]
    psi = np.zeros(k, dtype=np.float64)
    scale = float(np.median(cost)) + 1e-6
    for it in range(n_iter):
        assign = np.argmin(cost - psi[None, :], axis=1)
        mass = np.bincount(assign, weights=mu_weights, minlength=k)
        step = (0.8 * scale) / (1.0 + 0.04 * it)
        psi += step * (target_mass - mass)
        psi -= psi.mean()
    assign = np.argmin(cost - psi[None, :], axis=1)
    mass = np.bincount(assign, weights=mu_weights, minlength=k)
    return psi, assign, mass


def _log_gauss_full(x: np.ndarray, means: np.ndarray, chols: np.ndarray) -> np.ndarray:
    """Component log-densities for a full-covariance Gaussian mixture."""
    n, d = x.shape
    k = means.shape[0]
    out = np.empty((n, k), dtype=np.float64)
    for idx in range(k):
        diff = (x - means[idx]).T
        sol = np.linalg.solve(chols[idx], diff)
        log_det = 2.0 * float(np.sum(np.log(np.diag(chols[idx]))))
        out[:, idx] = -0.5 * (np.sum(sol * sol, axis=0) + log_det + d * _LOG2PI)
    return out


def _discover_sites(
    target: Any,
    dim: int,
    rng: np.random.Generator,
    n_init: int = 200,
    n_steps: int = 85,
    min_dist: float = 0.35,
    max_sites: int = 112,
) -> np.ndarray:
    """Multi-start Adam ascent followed by farthest-point site filtering."""
    x = rng.normal(0.0, 2.0, size=(n_init, dim))
    m_adam = np.zeros_like(x)
    v_adam = np.zeros_like(x)
    for i in range(n_steps):
        _, grad = target.value_and_grad_batch(x)
        grad = np.clip(grad, -1e4, 1e4)
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * grad * grad
        m_hat = m_adam / (1.0 - 0.9 ** (i + 1))
        v_hat = v_adam / (1.0 - 0.999 ** (i + 1))
        lr = 0.12 * (1.0 - 0.5 * i / float(n_steps))
        x = x + lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    lp = target.log_prob_batch(x)
    order = np.argsort(-lp)
    x = x[order]
    sites = [x[0]]
    for pt in x[1:]:
        dists = np.linalg.norm(np.asarray(sites) - pt, axis=1)
        if float(np.min(dists)) > min_dist:
            sites.append(pt)
            if len(sites) >= max_sites:
                break
    return np.asarray(sites, dtype=np.float64)


def _fit_cell_gaussians(
    particles: np.ndarray,
    mu_w: np.ndarray,
    sites: np.ndarray,
    assign: np.ndarray,
    shrink_cap: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate barycenter, anisotropic covariance Cholesky, and mass per Laguerre cell."""
    k_cells, d = sites.shape
    means = np.zeros((k_cells, d), dtype=np.float64)
    chols = np.zeros((k_cells, d, d), dtype=np.float64)
    weights = np.zeros(k_cells, dtype=np.float64)

    global_mean = mu_w @ particles
    global_var = max(
        float(np.sum(mu_w[:, None] * (particles - global_mean) ** 2) / max(d, 1)),
        0.05,
    )
    eye_d = np.eye(d, dtype=np.float64)

    for k in range(k_cells):
        mask = assign == k
        wk_sum = float(np.sum(mu_w[mask]))
        if int(np.sum(mask)) > d + 2 and wk_sum > 1e-9:
            wk = mu_w[mask] / wk_sum
            mk = wk @ particles[mask]
            diff = particles[mask] - mk
            cov = (diff * wk[:, None]).T @ diff
            ess_k = 1.0 / max(float(np.sum(wk * wk)), 1e-12)
            shrink = min(shrink_cap, (0.5 * d) / max(ess_k, 1.0))
            iso_var = float(np.trace(cov)) / d + 1e-3
            cov = (1.0 - shrink) * cov + shrink * iso_var * eye_d
            cov.flat[:: d + 1] += 1e-4
            cov = 0.5 * (cov + cov.T)
            means[k] = mk
            chols[k] = np.linalg.cholesky(cov)
            weights[k] = wk_sum
        else:
            means[k] = sites[k]
            chols[k] = np.sqrt(0.25 * global_var) * eye_d
            weights[k] = max(wk_sum, 1e-6)

    weights /= float(np.sum(weights))
    return means, chols, weights


def fit_and_sample_laguerre_sdot(
    target: Any,
    dim: int,
    seed: int = 0,
    n_cells: int = 112,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a Laguerre-Voronoi semi-discrete OT proposal and draw i.i.d. samples.

    Returns ``(samples, exact_log_q)`` where ``log_q`` is the exact logarithm
    of the normalized density of the fitted Laguerre cell mixture at each draw.
    """
    rng = np.random.default_rng(seed)
    d = int(dim)

    # Stage 1: discover support sites via multi-start ascent + farthest-point filter
    sites = _discover_sites(target, d, rng, max_sites=max(int(n_cells), 16))
    k_cells = len(sites)
    target_mass = np.full(k_cells, 1.0 / k_cells, dtype=np.float64)

    # Stage 2: initial defensive isotropic mixture around sites
    n_fit1 = 4096
    scales = np.array([0.45, 0.95], dtype=np.float64)
    comp1 = rng.integers(0, k_cells, size=n_fit1)
    sc_idx = rng.integers(0, len(scales), size=n_fit1)
    p1 = sites[comp1] + scales[sc_idx, None] * rng.normal(size=(n_fit1, d))
    sq1 = _sq_dists(p1, sites)
    lqs = [
        logsumexp(
            -0.5 * sq1 / (s * s) - 0.5 * d * np.log(2.0 * np.pi * s * s) - np.log(k_cells),
            axis=1,
        )
        for s in scales
    ]
    log_q1 = logsumexp(np.stack(lqs, axis=1) - np.log(len(scales)), axis=1)
    log_w1 = target.log_prob_batch(p1) - log_q1
    mu_w1 = np.exp(log_w1 - logsumexp(log_w1))

    # Solve semi-discrete Kantorovich dual and fit preliminary cell Gaussians
    _, assign1, _ = _laguerre_dual(sq1, mu_w1, target_mass, n_iter=60)
    means, chols, weights = _fit_cell_gaussians(p1, mu_w1, sites, assign1, shrink_cap=0.35)

    # Stage 3: adaptive refinement from inflated Laguerre cell mixture
    n_fit2 = 16384
    chols_inf = chols * 1.08
    comp2 = rng.choice(k_cells, size=n_fit2, p=weights)
    p2 = means[comp2] + np.einsum("nij,nj->ni", chols_inf[comp2], rng.normal(size=(n_fit2, d)))
    log_q2 = logsumexp(
        _log_gauss_full(p2, means, chols_inf) + np.log(weights)[None, :], axis=-1
    )
    log_w2 = target.log_prob_batch(p2) - log_q2
    mu_w2 = np.exp(log_w2 - logsumexp(log_w2))

    # Move Laguerre sites to cell barycenters and re-solve Kantorovich dual
    sites = means.copy()
    _, assign2, _ = _laguerre_dual(_sq_dists(p2, sites), mu_w2, target_mass, n_iter=80)
    means, chols, weights = _fit_cell_gaussians(p2, mu_w2, sites, assign2, shrink_cap=0.20)

    # Stage 4: exact i.i.d. draws from the weighted Laguerre cell mixture
    comp = rng.choice(k_cells, size=n_samples, p=weights)
    samples = means[comp] + np.einsum("nij,nj->ni", chols[comp], rng.normal(size=(n_samples, d)))
    log_comp = _log_gauss_full(samples, means, chols) + np.log(weights)[None, :]
    log_q = logsumexp(log_comp, axis=-1)
    return samples, log_q
