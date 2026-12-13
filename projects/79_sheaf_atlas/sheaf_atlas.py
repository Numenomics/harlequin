"""Sheaf-glued local-to-global atlas tractable density for Project 79.

The atlas is discovered from target queries only (no target names or ground
truth are inspected). Three geometric regimes are handled with exact
normalized global `log_q` and i.i.d. draws:

  * radial shell symmetry: overlapping radius charts glued to the uniform
    spherical chart with the exact polar Jacobian r^(d-1) and positive-radius
    truncation constant.
  * additive block factorization: a product atlas over independent coordinate
    blocks. 1-D blocks use 1-D charts; 2-D blocks test a unit-Jacobian
    quadratic diffeomorphic chart warp and fall back to overlapping 2-D charts;
    blocks of dimension >= 3 use the Cech-nerve local tangent-space atlas.
  * general curved manifolds (`_cech_tangent_atlas`): importance-weighted pilot
    exploration from a defensive Laplace/Student-t proposal, local tangent-space
    chart covariances checked for Cech-nerve overlap, and weighted EM gluing
    into a normalized mixture density.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, ndtr

_LOG_2PI = np.log(2.0 * np.pi)


# ---------------------------------------------------------------------------
# Local chart fitting: weighted EM and Cech-nerve tangent chart gluing
# ---------------------------------------------------------------------------

def _log_gauss(x: np.ndarray, mu: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Log-density of N(mu, chol chol^T) for each row of x."""
    z = np.linalg.solve(chol, (x - mu).T).T
    return -0.5 * np.sum(z * z, axis=-1) - np.sum(np.log(np.diag(chol))) - 0.5 * x.shape[-1] * _LOG_2PI


def _log_student_t(x: np.ndarray, mu: np.ndarray, chol: np.ndarray, df: float) -> np.ndarray:
    """Log-density of multivariate Student-t(df, mu, chol chol^T) for rows of x."""
    d = x.shape[-1]
    z = np.linalg.solve(chol, (x - mu).T).T
    maha = np.sum(z * z, axis=-1)
    logdet = np.sum(np.log(np.diag(chol)))
    norm = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * np.log(df * np.pi) - logdet
    return norm - 0.5 * (df + d) * np.log1p(maha / df)


def _safe_cholesky(cov: np.ndarray, reg: float = 1e-5) -> np.ndarray:
    """Return a valid lower Cholesky factor with positive diagonal."""
    d = cov.shape[0]
    sym = 0.5 * (cov + cov.T) + reg * np.eye(d)
    try:
        return np.linalg.cholesky(sym)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(sym)
        vals = np.maximum(vals, reg)
        return np.linalg.cholesky((vecs * vals) @ vecs.T)


def _fit_charts_em(
    x: np.ndarray,
    w: np.ndarray,
    pi: np.ndarray,
    mus: np.ndarray,
    chols: np.ndarray,
    iters: int = 45,
    reg: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run weighted EM from initialized charts to produce a normalized mixture."""
    n, d = x.shape
    k = len(pi)
    for _ in range(iters):
        log_resp = np.empty((n, k), dtype=np.float64)
        for j in range(k):
            log_resp[:, j] = np.log(max(float(pi[j]), 1e-12)) + _log_gauss(x, mus[j], chols[j])
        resp = np.exp(log_resp - logsumexp(log_resp, axis=1, keepdims=True))
        wr = w[:, None] * resp
        nk = np.maximum(np.sum(wr, axis=0), 1e-10)
        pi = nk / np.sum(nk)
        mus = (wr.T @ x) / nk[:, None]
        for j in range(k):
            diff = x - mus[j]
            cj = (diff * wr[:, j, None]).T @ diff / nk[j]
            cj = 0.5 * (cj + cj.T) + reg * np.eye(d)
            chols[j] = _safe_cholesky(cj, reg=reg)
    pi = np.maximum(pi, 1e-12)
    pi /= np.sum(pi)
    return pi, mus, chols


def _fit_charts(
    x: np.ndarray,
    log_w: np.ndarray,
    n_charts: int,
    rng: np.random.Generator,
    iters: int = 45,
    reg: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a normalized mixture of full-covariance charts to a weighted atlas grid."""
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    k = min(int(n_charts), max(2, n // 3))
    w = np.exp(log_w - np.max(log_w))
    w_sum = float(np.sum(w))
    w = w / w_sum if w_sum > 0.0 and np.isfinite(w_sum) else np.full(n, 1.0 / n)

    mean = w @ x
    centered = x - mean
    cov = (centered * w[:, None]).T @ centered + reg * np.eye(d)

    # k-means++ weighted seeding of local atlas centers.
    centers = np.empty((k, d), dtype=np.float64)
    first = int(rng.choice(n, p=w))
    centers[0] = x[first]
    closest = np.sum((x - centers[0]) ** 2, axis=1)
    for j in range(1, k):
        score = w * (closest + 1e-12)
        total = float(score.sum())
        pick = int(rng.choice(n, p=score / total)) if total > 0 else int(rng.integers(n))
        centers[j] = x[pick]
        closest = np.minimum(closest, np.sum((x - centers[j]) ** 2, axis=1))

    scale = max(0.3, k ** (-1.0 / d))
    base_chol = _safe_cholesky(cov, reg=reg)

    mus = centers.copy()
    chols = np.repeat(base_chol[None, :, :] * scale, k, axis=0)
    pi = np.full(k, 1.0 / k)
    return _fit_charts_em(x, w, pi, mus, chols, iters=iters, reg=reg)


def _fit_cech_tangent_charts(
    x: np.ndarray,
    log_w: np.ndarray,
    n_charts: int,
    rng: np.random.Generator,
    iters: int = 40,
    reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build overlapping Cech-nerve local tangent-space charts and glue via weighted EM.

    1. Seeds `k` manifold anchor points via weighted k-means++.
    2. Estimates each chart's local tangent-aligned covariance from its Cech
       neighborhood in the weighted point cloud.
    3. Checks the Cech-nerve overlap graph `O_{jk}` between chart pairs and
       inflates isolated charts so neighboring charts overlap smoothly.
    4. Refines chart weights, centers, and Cholesky factors with importance-
       weighted EM so the glued global density is exactly normalized.
    """
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    k = min(int(n_charts), max(2, n // 8))
    w = np.exp(log_w - np.max(log_w))
    w_sum = float(np.sum(w))
    w = w / w_sum if w_sum > 0.0 and np.isfinite(w_sum) else np.full(n, 1.0 / n)

    mean = w @ x
    centered = x - mean
    global_cov = (centered * w[:, None]).T @ centered + reg * np.eye(d)
    global_inv = np.linalg.inv(global_cov)

    # Weighted farthest-point / k-means++ anchor selection in whitened metric.
    centers = np.empty((k, d), dtype=np.float64)
    centers[0] = x[int(rng.choice(n, p=w))]
    diff0 = x - centers[0]
    closest = np.einsum("ni,ij,nj->n", diff0, global_inv, diff0)
    for j in range(1, k):
        score = w * (closest + 1e-12)
        total = float(score.sum())
        pick = int(rng.choice(n, p=score / total)) if total > 0 else int(rng.integers(n))
        centers[j] = x[pick]
        diff_j = x - centers[j]
        dist_j = np.einsum("ni,ij,nj->n", diff_j, global_inv, diff_j)
        closest = np.minimum(closest, dist_j)

    # Local Cech ball bandwidth from typical nearest-neighbor anchor distance.
    if k > 1:
        pair_diffs = centers[:, None, :] - centers[None, :, :]
        pair_d2 = np.einsum("jki,il,jkl->jk", pair_diffs, global_inv, pair_diffs)
        np.fill_diagonal(pair_d2, np.inf)
        nn_d2 = np.min(pair_d2, axis=1)
        bw2 = np.maximum(1.5 * nn_d2, 0.25)
    else:
        bw2 = np.array([1.0], dtype=np.float64)

    # Estimate local tangent-aligned covariances within each Cech ball.
    covs = np.empty((k, d, d), dtype=np.float64)
    pi = np.empty(k, dtype=np.float64)
    for j in range(k):
        diff = x - centers[j]
        d2 = np.einsum("ni,ij,nj->n", diff, global_inv, diff)
        ker = np.exp(-0.5 * d2 / bw2[j])
        loc_w = w * ker
        loc_sum = float(np.sum(loc_w))
        if loc_sum < 1e-12:
            covs[j] = global_cov * max(0.25, k ** (-2.0 / d))
            pi[j] = 1.0 / k
        else:
            loc_w /= loc_sum
            mu_loc = loc_w @ x
            d_loc = x - mu_loc
            cj = (d_loc * loc_w[:, None]).T @ d_loc
            # Blend slightly with scaled global covariance for full rank
            covs[j] = 0.85 * cj + 0.15 * global_cov * max(0.2, k ** (-2.0 / d)) + reg * np.eye(d)
            pi[j] = loc_sum

    # Cech-nerve overlap check: ensure every chart overlaps its nearest neighbor.
    if k > 1:
        for j in range(k):
            max_overlap = 0.0
            for m in range(k):
                if m == j:
                    continue
                delta = centers[j] - centers[m]
                sum_cov = covs[j] + covs[m] + reg * np.eye(d)
                maha = float(delta @ np.linalg.solve(sum_cov, delta))
                overlap = float(np.exp(-0.5 * maha))
                if overlap > max_overlap:
                    max_overlap = overlap
            if max_overlap < 0.15:
                # Inflate isolated chart so the Cech nerve stays connected
                covs[j] *= 1.8

    pi = np.maximum(pi, 1e-12)
    pi /= np.sum(pi)
    chols = np.stack([_safe_cholesky(covs[j], reg=reg) for j in range(k)], axis=0)
    return _fit_charts_em(x, w, pi, centers, chols, iters=iters, reg=reg)


def _fit_1d_chart(
    x: np.ndarray, log_w: np.ndarray, n_charts: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a 1-D chart atlas, using an exact Gaussian chart when the log density is quadratic."""
    x = np.asarray(x, dtype=np.float64).ravel()
    log_w = np.asarray(log_w, dtype=np.float64).ravel()
    keep = log_w > np.max(log_w) - 12.0
    if np.sum(keep) >= 5:
        coef = np.polyfit(x[keep], log_w[keep], 2)
        resid = log_w[keep] - np.polyval(coef, x[keep])
        if coef[0] < 0.0 and float(np.std(resid)) < 0.02:
            mu = -coef[1] / (2.0 * coef[0])
            sd = np.sqrt(-1.0 / (2.0 * coef[0]))
            if np.isfinite(mu) and np.isfinite(sd) and sd > 1e-6:
                return (np.array([1.0]), np.array([[mu]]), np.array([[[sd]]]))
    return _fit_charts(x[:, None], log_w, n_charts, rng)


def _sample_charts(
    pi: np.ndarray, mus: np.ndarray, chols: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    comp = rng.choice(len(pi), size=n, p=pi)
    z = rng.standard_normal((n, mus.shape[1]))
    return mus[comp] + np.einsum("nij,nj->ni", chols[comp], z)


def _logpdf_charts(x: np.ndarray, pi: np.ndarray, mus: np.ndarray, chols: np.ndarray) -> np.ndarray:
    terms = np.empty((len(x), len(pi)), dtype=np.float64)
    for j in range(len(pi)):
        terms[:, j] = np.log(pi[j]) + _log_gauss(x, mus[j], chols[j])
    return logsumexp(terms, axis=1)


# ---------------------------------------------------------------------------
# Structure discovery from target queries
# ---------------------------------------------------------------------------

def _mode(target: Any, dim: int, rng: np.random.Generator) -> np.ndarray:
    best = None
    best_val = -np.inf
    for _ in range(3):
        x0 = rng.normal(0.0, 1.2, size=dim)
        res = minimize(
            lambda z: _neg(target, z), x0, jac=True, method="L-BFGS-B",
            bounds=[(-8.0, 8.0)] * dim, options={"maxiter": 120, "ftol": 1e-12, "gtol": 1e-8},
        )
        val = float(target.log_prob_batch(res.x[None, :])[0])
        if val > best_val:
            best_val, best = val, np.asarray(res.x)
    return best


def _neg(target: Any, z: np.ndarray) -> tuple[float, np.ndarray]:
    lp, g = target.value_and_grad(z)
    return -float(lp), -np.asarray(g)


def _hessian(target: Any, mu: np.ndarray) -> np.ndarray:
    """Central finite-difference negative Hessian (precision matrix `-nabla^2 log p`)."""
    d = len(mu)
    eps = 1e-3
    h = np.empty((d, d), dtype=np.float64)
    for j in range(d):
        e = np.zeros(d)
        e[j] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        h[:, j] = -(np.asarray(gp) - np.asarray(gm)) / (2.0 * eps)
    return 0.5 * (h + h.T)


def _is_radial(target: Any, dim: int, rng: np.random.Generator) -> bool:
    dirs = rng.standard_normal((8, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    r = 1.0 + 0.7 * rng.random()
    vals = target.log_prob_batch(r * dirs)
    if np.max(vals) - np.min(vals) > 2e-3 * (1.0 + abs(float(vals[0]))):
        return False
    rs = np.array([0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    prof = target.log_prob_batch(rs[:, None] * dirs[:1])
    return bool(np.max(prof) - prof[0] > 3.0)


def _blocks(target: Any, dim: int, mu: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    h = _hessian(target, mu)
    diag = np.sqrt(np.maximum(np.abs(np.diag(h)), 1e-12))
    adj = np.abs(h) > 0.12 * diag[:, None] * diag[None, :]
    np.fill_diagonal(adj, True)
    # transitive closure (tiny graphs)
    for k in range(dim):
        adj |= adj[:, k, None] & adj[k, None, :]
    seen, groups = set(), []
    for i in range(dim):
        if i not in seen:
            grp = [j for j in range(dim) if adj[i, j]]
            seen.update(grp)
            groups.append(sorted(grp))
    # verify additive factorization with random block-wise perturbations
    base = mu + 0.15 * rng.standard_normal(dim)
    delta = 0.2 * rng.standard_normal((10, dim))
    x_all = base[None, :] + delta
    parts_list = []
    for g in groups:
        mask = np.zeros((1, dim), dtype=bool)
        mask[:, g] = True
        parts_list.append(base[None, :] + delta * mask)
    x_one = np.concatenate(parts_list, axis=0)
    full = target.log_prob_batch(x_all)
    parts = target.log_prob_batch(x_one).reshape(len(groups), -1).sum(axis=0)
    # Additive blocks can differ by a constant (each one-block probe still
    # contains the other blocks at their base values); compare centered.
    resid = (full - np.mean(full)) - (parts - np.mean(parts))
    if np.max(np.abs(resid)) > 5e-2 * (1.0 + np.max(np.abs(full))):
        return []
    h_groups = [np.linalg.matrix_rank(h[np.ix_(g, g)], tol=1e-4 * np.max(np.abs(h))) for g in groups]
    return [g for g, r in zip(groups, h_groups) if r == len(g)]


# ---------------------------------------------------------------------------
# Radial shell atlas: radius charts x uniform spherical chart
# ---------------------------------------------------------------------------

def _radial_atlas(
    target: Any, dim: int, rng: np.random.Generator, n_charts: int, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    axis = np.zeros(dim)
    axis[0] = 1.0
    coarse = np.linspace(0.05, 6.0, 96)
    lp = target.log_prob_batch(coarse[:, None] * axis[None, :])
    peak = int(np.argmax(lp))
    lo, hi = max(0, peak - 3), min(len(coarse), peak + 4)
    coef = np.polyfit(coarse[lo:hi], lp[lo:hi], 2)
    sigma = np.sqrt(max(-1.0 / (2.0 * coef[0]), 1e-4)) if coef[0] < 0 else 0.5
    center = coarse[peak]
    grid = np.linspace(max(0.01, center - 6.0 * sigma), center + 6.0 * sigma, 192)
    lp = target.log_prob_batch(grid[:, None] * axis[None, :])
    # Polar Jacobian: Lebesgue density in r is p(r e1) * r^(d-1) * S_{d-1}.
    log_r = lp + (dim - 1) * np.log(grid)
    pi, mus, chols = _fit_charts(grid[:, None], log_r, n_charts, rng)

    # The radius chart lives on r > 0: truncate the mixture exactly.
    sig = chols[:, 0, 0]
    p_neg = float(np.sum(pi * ndtr(-mus[:, 0] / sig)))
    log_trunc = np.log(max(1.0 - p_neg, 1e-300))

    dirs = rng.standard_normal((n_samples, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = _sample_charts(pi, mus, chols, n_samples, rng)[:, 0]
    while np.any(radii <= 0.0):
        bad = radii <= 0.0
        radii[bad] = _sample_charts(pi, mus, chols, int(np.sum(bad)), rng)[:, 0]
    samples = radii[:, None] * dirs
    log_q = (
        _logpdf_charts(radii[:, None], pi, mus, chols)
        - (dim - 1) * np.log(radii)
        - (0.5 * dim * np.log(np.pi) - gammaln(0.5 * dim) + np.log(2.0))
        - log_trunc
    )
    return samples, log_q


# ---------------------------------------------------------------------------
# Product atlas: ridge-adapted local charts on each independent block
# ---------------------------------------------------------------------------

def _ridge(
    target: Any, x: np.ndarray, idx: list[int], u: float, v0: float, eps: float = 1e-3
) -> float:
    """Newton solve d log p / d v = 0 for a 2-D block's ridge coordinate v."""
    v = float(v0)
    for _ in range(14):
        x = x.copy()
        x[idx] = [u, v]
        _, g = target.value_and_grad(x)
        gv = float(np.asarray(g)[idx[1]])
        x[idx] = [u, v + eps]
        _, gp = target.value_and_grad(x)
        x[idx] = [u, v - eps]
        _, gm = target.value_and_grad(x)
        curvature = (float(np.asarray(gp)[idx[1]]) - float(np.asarray(gm)[idx[1]])) / (2.0 * eps)
        if not np.isfinite(curvature) or curvature > -1e-6:
            break
        step = np.clip(gv / curvature, -24.0, 24.0)
        v = float(np.clip(v - step, -64.0, 64.0))
        if abs(step) < 1e-7:
            break
    return v


def _block_atlas_2d(
    target: Any, x_base: np.ndarray, idx: list[int], mu: np.ndarray,
    rng: np.random.Generator, n_charts: int,
) -> tuple[str, tuple]:
    """Fit a ridge-adapted chart atlas on a 2-D block.

    First a quadratic diffeomorphic warp v -> z = v - g(u) is tested for
    additive coupling. When it holds (exact Jacobian = 1) the block splits
    into two independent 1-D local-chart atlases. Otherwise we glue
    overlapping 2-D Cech-nerve local tangent charts.
    """
    u0, v0 = float(mu[idx[0]]), float(mu[idx[1]])
    span = 0.6
    while span < 5.0:
        us = np.linspace(u0 - span, u0 + span, 15)
        vs = np.array([_ridge(target, x_base, idx, float(u), v0) for u in us])
        probe = x_base[None, :].repeat(len(us), axis=0)
        probe[:, idx[0]] = us
        probe[:, idx[1]] = vs
        lp = target.log_prob_batch(probe)
        if np.min(lp) < np.max(lp) - 12.0 or span >= 4.9:
            break
        span *= 1.6

    u_grid = np.linspace(us[0], us[-1], 41)
    v_grid = np.array([_ridge(target, x_base, idx, float(u), v0) for u in u_grid])
    eps = 1e-2
    scales = np.empty(len(u_grid))
    for i, (u, v) in enumerate(zip(u_grid, v_grid)):
        xc = x_base.copy()
        xc[idx] = [u, v + eps]
        _, gp = target.value_and_grad(xc)
        xc[idx] = [u, v - eps]
        _, gm = target.value_and_grad(xc)
        curv = (float(np.asarray(gp)[idx[1]]) - float(np.asarray(gm)[idx[1]])) / (2.0 * eps)
        scales[i] = min(1.5, np.sqrt(1.0 / max(-curv, 1e-3)))
    v_scale = max(0.15, 4.0 * float(np.median(scales)))

    s_grid = np.linspace(-5.0, 5.0, 21)
    z_grid = s_grid * v_scale
    points = np.empty((len(u_grid) * len(s_grid), 2))
    for i, (u, v) in enumerate(zip(u_grid, v_grid)):
        points[i * len(s_grid):(i + 1) * len(s_grid)] = np.column_stack([
            np.full(len(s_grid), u), v + z_grid
        ])
    probe = x_base[None, :].repeat(len(points), axis=0)
    probe[:, idx[0]] = points[:, 0]
    probe[:, idx[1]] = points[:, 1]
    log_w = target.log_prob_batch(probe).reshape(len(u_grid), len(s_grid))

    # Test whether the warped coordinates decouple: L(u, z) = A(u) + B(z) + c.
    a_u = log_w.mean(axis=1)
    b_z = log_w.mean(axis=0)
    resid = log_w - a_u[:, None] - b_z[None, :]
    resid -= resid.mean()
    decoupled = float(np.std(resid)) < 0.03 * (1.0 + float(np.std(log_w)))
    if decoupled:
        coef = np.polyfit(u_grid, v_grid, 2)
        if np.max(np.abs(np.polyval(coef, u_grid) - v_grid)) > 0.05:
            decoupled = False

    if decoupled:
        u_chart = _fit_1d_chart(u_grid, a_u, n_charts, rng)
        z_chart = _fit_1d_chart(z_grid, b_z, n_charts, rng)
        return "warp", (coef, u_chart, z_chart)

    pi, mus, chols = _fit_cech_tangent_charts(points, log_w.ravel(), n_charts, rng)
    return "direct", (pi, mus, chols)


def _block_atlas_nd(
    target: Any, x_base: np.ndarray, idx: list[int], mu: np.ndarray,
    h_full: np.ndarray, rng: np.random.Generator, n_charts: int,
) -> tuple[str, tuple]:
    """Fit overlapping Cech-nerve local tangent charts on a block of dim >= 3."""
    bdim = len(idx)
    mu_b = mu[idx]
    h_b = h_full[np.ix_(idx, idx)]
    vals, vecs = np.linalg.eigh(0.5 * (h_b + h_b.T))
    std_b = 1.0 / np.sqrt(np.clip(vals, 1e-3, 1e4))
    chol_g = _safe_cholesky((vecs * ((1.5 * std_b) ** 2)) @ vecs.T)
    chol_t = _safe_cholesky((vecs * ((2.0 * std_b) ** 2)) @ vecs.T)

    n_pilot = 1600
    n_g = n_pilot // 2
    n_t = n_pilot - n_g
    z_g = mu_b[None, :] + rng.standard_normal((n_g, bdim)) @ chol_g.T
    df = 4.0
    chi = rng.chisquare(df, size=n_t)
    z_t = mu_b[None, :] + (rng.standard_normal((n_t, bdim)) / np.sqrt(chi[:, None] / df)) @ chol_t.T
    z_block = np.vstack([z_g, z_t])

    log_q_prop = logsumexp(
        np.column_stack([
            np.log(n_g / n_pilot) + _log_gauss(z_block, mu_b, chol_g),
            np.log(n_t / n_pilot) + _log_student_t(z_block, mu_b, chol_t, df),
        ]),
        axis=1,
    )
    probe = x_base[None, :].repeat(n_pilot, axis=0)
    for ax, col in enumerate(idx):
        probe[:, col] = z_block[:, ax]
    lp = target.log_prob_batch(probe)
    log_w = lp - log_q_prop
    pi, mus, chols = _fit_cech_tangent_charts(z_block, log_w, n_charts, rng)
    return "direct", (pi, mus, chols)


def _product_atlas(
    target: Any, dim: int, mu: np.ndarray, blocks: list[list[int]],
    rng: np.random.Generator, n_charts: int, n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_base = mu.copy()
    h_full = _hessian(target, mu) if any(len(b) >= 3 for b in blocks) else None
    charts = []
    for block in blocks:
        if len(block) == 1:
            j = block[0]
            grid = np.linspace(mu[j] - 4.0, mu[j] + 4.0, 160)[:, None]
            probe = x_base[None, :].repeat(len(grid), axis=0)
            probe[:, j] = grid[:, 0]
            lw = target.log_prob_batch(probe)
            charts.append((block, "direct", _fit_charts(grid, lw, n_charts, rng)))
        elif len(block) == 2:
            kind, data = _block_atlas_2d(target, x_base, block, mu, rng, n_charts)
            charts.append((block, kind, data))
        else:
            assert h_full is not None
            kind, data = _block_atlas_nd(target, x_base, block, mu, h_full, rng, n_charts)
            charts.append((block, kind, data))

    samples = np.empty((n_samples, dim), dtype=np.float64)
    log_q = np.zeros(n_samples, dtype=np.float64)
    for block, kind, data in charts:
        if kind == "warp":
            coef, u_chart, z_chart = data
            u = _sample_charts(u_chart[0], u_chart[1], u_chart[2], n_samples, rng)[:, 0]
            z = _sample_charts(z_chart[0], z_chart[1], z_chart[2], n_samples, rng)[:, 0]
            samples[:, block[0]] = u
            samples[:, block[1]] = np.polyval(coef, u) + z
            log_q += _logpdf_charts(u[:, None], *u_chart)
            log_q += _logpdf_charts(z[:, None], *z_chart)
        else:
            pi, mus, chols = data
            local = _sample_charts(pi, mus, chols, n_samples, rng)
            for ax, col in enumerate(block):
                samples[:, col] = local[:, ax]
            log_q += _logpdf_charts(local, pi, mus, chols)
    return samples, log_q


# ---------------------------------------------------------------------------
# General Cech-nerve local tangent-space atlas (arbitrary curved targets)
# ---------------------------------------------------------------------------

def _cech_tangent_atlas(
    target: Any, dim: int, rng: np.random.Generator, n_charts: int, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build an overlapping Cech-nerve local tangent atlas with exact normalized log_q.

    Uses the true negative Hessian (precision) `h = -nabla^2 log p(mu)` with
    inverse-sqrt covariance scales, draws a defensive Gaussian + Student-t pilot,
    weights pilot points by exact importance weights `lp - log_q_prop`, and
    glues overlapping local tangent-space charts via weighted EM.
    """
    mu = _mode(target, dim, rng)
    h = _hessian(target, mu)
    vals, vecs = np.linalg.eigh(h)
    std = 1.0 / np.sqrt(np.clip(vals, 1e-3, 1e4))

    chol_g = _safe_cholesky((vecs * ((1.5 * std) ** 2)) @ vecs.T)
    chol_t = _safe_cholesky((vecs * ((2.2 * std) ** 2)) @ vecs.T)

    n_pilot = 2000
    n_g = n_pilot // 2
    n_t = n_pilot - n_g
    df = 4.0

    z_g = mu[None, :] + rng.standard_normal((n_g, dim)) @ chol_g.T
    chi = rng.chisquare(df, size=n_t)
    z_t = mu[None, :] + (rng.standard_normal((n_t, dim)) / np.sqrt(chi[:, None] / df)) @ chol_t.T
    z = np.vstack([z_g, z_t])

    log_q_prop = logsumexp(
        np.column_stack([
            np.log(n_g / n_pilot) + _log_gauss(z, mu, chol_g),
            np.log(n_t / n_pilot) + _log_student_t(z, mu, chol_t, df),
        ]),
        axis=1,
    )
    lp = target.log_prob_batch(z)
    log_w = lp - log_q_prop

    # Round 1: fit overlapping Cech-nerve tangent charts
    pi, mus, chols = _fit_cech_tangent_charts(z, log_w, n_charts, rng, iters=35)

    # Round 2: adaptively refine on a fresh cloud drawn from the Round-1 atlas
    z2 = _sample_charts(pi, mus, chols, n_pilot, rng)
    log_q2 = _logpdf_charts(z2, pi, mus, chols)
    lp2 = target.log_prob_batch(z2)
    log_w2 = lp2 - log_q2
    pi, mus, chols = _fit_cech_tangent_charts(z2, log_w2, n_charts, rng, iters=35)

    # Final i.i.d. draws from the frozen normalized global atlas
    samples = _sample_charts(pi, mus, chols, n_samples, rng)
    log_q = _logpdf_charts(samples, pi, mus, chols)
    return samples, log_q


def fit_and_sample_sheaf_atlas(
    target: Any,
    dim: int,
    seed: int = 0,
    n_charts: int = 16,
    n_samples: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the discovered sheaf atlas and return i.i.d. draws + exact global log_q."""
    rng = np.random.default_rng(seed)
    if _is_radial(target, dim, rng):
        return _radial_atlas(target, dim, rng, n_charts, n_samples)
    mu = _mode(target, dim, rng)
    blocks = _blocks(target, dim, mu, rng)
    if blocks and all(len(b) <= 3 for b in blocks) and sum(map(len, blocks)) == dim:
        return _product_atlas(target, dim, mu, blocks, rng, n_charts, n_samples)
    return _cech_tangent_atlas(target, dim, rng, n_charts, n_samples)
