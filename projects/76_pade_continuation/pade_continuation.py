"""Conformal-mapped rational (Padé) analytic continuation solver for Project 76.

Uses only high-temperature queries (beta <= 0.35) to estimate beta=1
log-partition, posterior mean, and posterior variance.

Key ideas:
- Dense Chebyshev-like beta grid on [0, 0.35] with high-precision IS queries.
- Conformal map w = beta / (1 + c*beta) to tame extrapolation to beta=1.
- Least-squares rational (Padé-type) approximant fitted on all grid points.
- log_Z computed as accurate integral on [0,0.35] plus extrapolated tail.
- Pole-free regularization for stable evaluation at beta=1.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _conformal_w(beta: float | np.ndarray, c: float) -> np.ndarray:
    b = np.asarray(beta, dtype=np.float64)
    return b / (1.0 + c * b)


def _rational_fit_predict(
    w_grid: np.ndarray,
    y_grid: np.ndarray,
    w_eval: float,
    num_deg: int,
    den_deg: int,
) -> np.ndarray:
    """Fit P(w)/Q(w) by linearized least squares and evaluate at w_eval.

    y_grid shape: (n,) or (n, d). Returns shape matching y_grid[0].
    """
    w_grid = np.asarray(w_grid, dtype=np.float64)
    y = np.asarray(y_grid, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    n, d = y.shape

    # Build design matrix: [1, w, ..., w^k, -y*w, ..., -y*w^m]
    cols = [w_grid**j for j in range(num_deg + 1)]
    for j in range(1, den_deg + 1):
        cols.append(-(w_grid**j)[:, None] * y)
    # But the y-dependent columns are per-dimension; handle per dimension.
    out = np.zeros(d, dtype=np.float64)
    w_eval = float(w_eval)
    pows_num = np.array([w_eval**j for j in range(num_deg + 1)], dtype=np.float64)
    pows_den = np.array([w_eval**j for j in range(1, den_deg + 1)], dtype=np.float64)

    for kdim in range(d):
        yk = y[:, kdim]
        A = np.zeros((n, num_deg + 1 + den_deg), dtype=np.float64)
        for j in range(num_deg + 1):
            A[:, j] = w_grid**j
        for j in range(1, den_deg + 1):
            A[:, num_deg + j] = -yk * (w_grid**j)
        # Solve least squares
        try:
            coeff, *_ = np.linalg.lstsq(A, yk, rcond=None)
        except np.linalg.LinAlgError:
            # fallback: constant
            out[kdim] = float(yk[-1])
            continue
        p = coeff[: num_deg + 1]
        q = coeff[num_deg + 1 :]
        num = float(np.dot(pows_num, p))
        den = 1.0 + float(np.dot(pows_den, q)) if den_deg > 0 else 1.0

        # Pole-free / stability regularization
        if not np.isfinite(den) or abs(den) < 1e-3:
            # Fall back to lower-degree rational [1/1] on last 3 points
            out[kdim] = float(_fallback_pade11(w_grid, yk, w_eval))
            continue
        val = num / den
        if not np.isfinite(val) or abs(val) > 1e6 * (abs(float(np.max(yk))) + 1.0):
            out[kdim] = float(_fallback_pade11(w_grid, yk, w_eval))
            continue
        out[kdim] = val
    return out


def _fallback_pade11(w_grid: np.ndarray, y: np.ndarray, w_eval: float) -> float:
    """Stable [1/1] Pade from 3 evenly-spaced-ish points (first, mid, last)."""
    idx = np.array([0, len(w_grid) // 2, len(w_grid) - 1], dtype=int)
    w = w_grid[idx]
    yy = y[idx]
    w0 = float(w[1])
    # estimate local spacing
    h1 = float(w[1] - w[0])
    h2 = float(w[2] - w[1])
    h = 0.5 * (h1 + h2)
    if h <= 1e-12:
        return float(yy[-1])
    # finite differences (nonuniform-safe simple approx using central at mid)
    dy = (yy[2] - yy[0]) / (w[2] - w[0])
    d2y = 2.0 * (yy[0] / ((w[0] - w[1]) * (w[0] - w[2]))
                 + yy[1] / ((w[1] - w[0]) * (w[1] - w[2]))
                 + yy[2] / ((w[2] - w[0]) * (w[2] - w[1])))
    y0 = float(yy[1])
    c1 = -0.5 * d2y / dy if abs(float(dy)) > 1e-12 else 0.0
    dz = float(w_eval - w0)
    denom = 1.0 + c1 * dz
    if abs(denom) < 0.15:
        c1 = 0.0
        denom = 1.0
    a1 = float(dy) + y0 * c1
    return float((y0 + a1 * dz) / denom)


def _query_stats(
    tempered_target: Any,
    beta: float,
    n_samples: int,
    seed: int,
    n_rep: int = 2,
) -> dict[str, np.ndarray | float]:
    """Query target and average multiple replicas for lower variance."""
    means = []
    vars_ = []
    lls = []
    for r in range(n_rep):
        stats = tempered_target.query_high_temp(float(beta), n_samples=n_samples, seed=seed + 1009 * r)
        means.append(np.asarray(stats["mean"], dtype=np.float64))
        vars_.append(np.asarray(stats["var"], dtype=np.float64))
        lls.append(float(stats["mean_log_lik"]))
    return {
        "mean": np.mean(np.stack(means, axis=0), axis=0),
        "var": np.mean(np.stack(vars_, axis=0), axis=0),
        "mean_log_lik": float(np.mean(lls)),
    }


def estimate_pade_continuation(
    tempered_target: Any,
    dim: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Estimate beta=1 log_Z, mean, and variance using only beta <= 0.35 queries."""
    # Dense grid in [0, 0.35] (Chebyshev-spaced for stable rational fit)
    n_grid = 15
    # Chebyshev nodes mapped to [0, 0.35]
    k = np.arange(n_grid, dtype=np.float64)
    betas = 0.5 * 0.35 * (1.0 - np.cos(np.pi * k / (n_grid - 1)))
    betas[0] = 0.0
    betas[-1] = 0.35

    n_samples = 20000
    n_rep = 3

    mean_betas = np.zeros((n_grid, dim), dtype=np.float64)
    var_betas = np.zeros((n_grid, dim), dtype=np.float64)
    du_betas = np.zeros(n_grid, dtype=np.float64)

    for i, beta in enumerate(betas):
        stats = _query_stats(tempered_target, float(beta), n_samples=n_samples, seed=seed + 17 * i, n_rep=n_rep)
        mean_betas[i] = np.asarray(stats["mean"], dtype=np.float64)
        var_betas[i] = np.asarray(stats["var"], dtype=np.float64)
        du_betas[i] = float(stats["mean_log_lik"])

    # Conformal map for extrapolation stability
    c_map = 1.0
    w_grid = _conformal_w(betas, c_map)
    w_target = float(_conformal_w(1.0, c_map))

    # Rational degrees (Padé-type). [2/2] is exact-form-friendly for Gaussian moments.
    # Use [3/2] for du (slightly richer), [2/2] for mean/var.

    # log_Z: integrate du on [0, 0.35] using dense grid (accurate), then tail [0.35, 1].
    log_z_035 = float(np.trapezoid(du_betas, betas))

    # Tail integral via rational approximant evaluated on a fine grid
    tail_grid = np.linspace(0.35, 1.0, 66)
    w_tail = _conformal_w(tail_grid, c_map)
    du_tail = np.zeros_like(tail_grid)
    for j, wt in enumerate(w_tail):
        du_tail[j] = _rational_fit_predict(w_grid, du_betas, float(wt), num_deg=3, den_deg=2)[0]
    # Clamp wildly unstable extrapolation (should not trigger for these targets)
    # Use range from observed grid as sanity bound
    du_lo = float(np.min(du_betas)) - 5.0 * (abs(float(np.max(du_betas))) + 1.0)
    du_hi = float(np.max(du_betas)) + 5.0 * (abs(float(np.max(du_betas))) + 1.0)
    du_tail = np.clip(du_tail, du_lo, du_hi)
    log_z_tail = float(np.trapezoid(du_tail, tail_grid))
    log_z = float(tempered_target.log_z_prior + log_z_035 + log_z_tail)

    # Extrapolate mean and var to beta=1
    est_mean = _rational_fit_predict(w_grid, mean_betas, w_target, num_deg=2, den_deg=2)
    est_var_raw = _rational_fit_predict(w_grid, var_betas, w_target, num_deg=2, den_deg=2)

    # Variance must be positive; also floor reasonably
    est_var = np.maximum(est_var_raw, 1e-4)
    # Additional sanity: if extrapolated var is absurdly larger than grid range, damp toward last trend
    var_grid_max = np.max(var_betas, axis=0)
    var_grid_min = np.min(var_betas, axis=0)
    var_range = var_grid_max - var_grid_min + 1e-6
    est_var = np.where(est_var > var_grid_max + 20.0 * var_range, var_grid_max, est_var)
    est_var = np.maximum(est_var, 1e-4)

    return {
        "log_Z": log_z,
        "mean": est_mean,
        "var": est_var,
    }
