"""Deterministic spectral / multi-mode Gauss-Hermite solver for Project 89.

Multi-start MAP discovery + full-covariance Laplace whitening per mode +
partition-of-unity weighted Gauss-Hermite quadrature. Zero RNG during solve.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _neg_val_grad(target: Any, x: np.ndarray) -> tuple[float, np.ndarray]:
    lp, g = target.value_and_grad(x)
    return -float(lp), -np.asarray(g, dtype=np.float64)


def _find_modes(target: Any, dim: int) -> list[tuple[np.ndarray, float]]:
    # Deterministic starts: origin + axis-aligned probes (captures bimodality on dim0).
    starts = [np.zeros(dim, dtype=np.float64)]
    for d in range(dim):
        for s in (-2.0, 2.0):
            v = np.zeros(dim, dtype=np.float64)
            v[d] = s
            starts.append(v)
    # Extra probes along dim0 where targets place multimodality.
    for s in (-1.0, 1.0, -3.5, 3.5):
        v = np.zeros(dim, dtype=np.float64)
        v[0] = s
        starts.append(v)

    modes: list[tuple[np.ndarray, float]] = []
    for x0 in starts:
        try:
            res = minimize(
                lambda x: _neg_val_grad(target, x),
                x0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 60, "gtol": 1e-8},
            )
            mu = np.asarray(res.x, dtype=np.float64)
            lp = -float(res.fun)
        except Exception:
            # Fall back to start point evaluation.
            lp, _ = target.value_and_grad(x0)
            mu = x0.copy()
            lp = float(lp)
        # Deduplicate.
        is_new = True
        for i, (m, lp_m) in enumerate(modes):
            if np.max(np.abs(mu - m)) < 0.35:
                if lp > lp_m:
                    modes[i] = (mu, lp)
                is_new = False
                break
        if is_new:
            modes.append((mu, lp))

    if not modes:
        lp0, _ = target.value_and_grad(np.zeros(dim))
        modes = [(np.zeros(dim, dtype=np.float64), float(lp0))]

    # Keep best modes (by log prob) to limit cost.
    modes.sort(key=lambda t: t[1], reverse=True)
    return modes[:4]


def _full_hessian_neglog(target: Any, mu: np.ndarray, dim: int) -> np.ndarray:
    # Central-difference Hessian of negative log prob from gradients.
    eps = 1e-4
    h = np.zeros((dim, dim), dtype=np.float64)
    for i in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[i] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        # d/dx_i (-grad_lp)_j = -d^2 lp / dx_i dx_j
        h[:, i] = -(np.asarray(gp, dtype=np.float64) - np.asarray(gm, dtype=np.float64)) / (2.0 * eps)
    # Symmetrize.
    h = 0.5 * (h + h.T)
    # Ensure positive definite.
    eigvals, eigvecs = np.linalg.eigh(h)
    floor = 1e-3
    eigvals = np.maximum(eigvals, floor)
    return (eigvecs * eigvals) @ eigvecs.T


def _proposal_from_mode(target: Any, mu: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, float]:
    h = _full_hessian_neglog(target, mu, dim)
    # Covariance = inv(h)
    cov = np.linalg.inv(h)
    cov = 0.5 * (cov + cov.T)
    # Cholesky for sampling transform.
    jitter = 1e-9
    for _ in range(6):
        try:
            L = np.linalg.cholesky(cov + jitter * np.eye(dim))
            break
        except np.linalg.LinAlgError:
            jitter *= 10.0
    else:
        # Fallback diagonal.
        diag = np.maximum(np.diag(cov), 1e-4)
        L = np.diag(np.sqrt(diag))
        cov = np.diag(diag)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        diag = np.maximum(np.diag(cov), 1e-4)
        cov = np.diag(diag)
        L = np.diag(np.sqrt(diag))
        logdet = float(np.sum(np.log(diag)))
    return cov, L, float(logdet)


def _gh_rule(order: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    xs_1d, ws_1d = np.polynomial.hermite_e.hermegauss(order)
    # Probabilist weights: sum ws_1d = sqrt(2pi), want sum = 1
    log_ws_1d = np.log(ws_1d) - 0.5 * np.log(2.0 * np.pi)
    grids = np.meshgrid(*([xs_1d] * dim), indexing="ij")
    z_pts = np.stack([g.ravel() for g in grids], axis=-1)
    w_grids = np.meshgrid(*([log_ws_1d] * dim), indexing="ij")
    log_w = np.sum(np.stack([w.ravel() for w in w_grids], axis=-1), axis=-1)
    return z_pts, log_w


def _log_gaussian(x: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray, logdet: float, dim: int) -> np.ndarray:
    d = x - mu[None, :]
    quad = np.sum((d @ cov_inv) * d, axis=-1)
    return -0.5 * (dim * np.log(2.0 * np.pi) + logdet + quad)


def _mode_log_mixture(x_pts: np.ndarray, proposals: list[dict[str, Any]], log_alpha: np.ndarray, dim: int) -> np.ndarray:
    return logsumexp(
        np.stack(
            [
                (log_alpha[j] + _log_gaussian(x_pts, proposals[j]["mu"], proposals[j]["cov_inv"], proposals[j]["logdet"], dim))
                for j in range(len(proposals))
            ],
            axis=-1,
        ),
        axis=-1,
    )


def _weighted_q95(
    target: Any,
    proposals: list[dict[str, Any]],
    log_alpha: np.ndarray,
    alpha: np.ndarray,
    dim: int,
) -> float:
    # Fine 1D marginal along x0 using GH over remaining dims for each z0 slice.
    # Budget-aware choices.
    if dim <= 2:
        n0, order_rest = 161, 11
    elif dim <= 4:
        n0, order_rest = 121, 5
    else:
        n0, order_rest = 61, 3

    z0_rule, w0 = np.polynomial.hermite_e.hermegauss(n0)
    log_w0 = np.log(w0) - 0.5 * np.log(2.0 * np.pi)

    if dim == 1:
        z_rest = np.zeros((1, 0), dtype=np.float64)
        log_w_rest = np.array([0.0], dtype=np.float64)
    else:
        z_rest, log_w_rest = _gh_rule(order_rest, dim - 1)

    slice_x0: list[float] = []
    slice_logmass: list[float] = []
    for i, p in enumerate(proposals):
        L = p["L"]
        mu = p["mu"]
        for k in range(len(z0_rule)):
            z0 = float(z0_rule[k])
            z = np.empty((z_rest.shape[0], dim), dtype=np.float64)
            z[:, 0] = z0
            if dim > 1:
                z[:, 1:] = z_rest
            x_pts = mu[None, :] + z @ L.T
            log_p = np.asarray(target.log_prob_batch(x_pts), dtype=np.float64)
            log_q_mix = _mode_log_mixture(x_pts, proposals, log_alpha, dim)
            log_w = np.log(alpha[i] + 1e-300) + float(log_w0[k]) + log_w_rest + log_p - log_q_mix
            slice_x0.append(float(x_pts[0, 0]))
            slice_logmass.append(float(logsumexp(log_w)))

    slice_x0_arr = np.array(slice_x0, dtype=np.float64)
    slice_logmass_arr = np.array(slice_logmass, dtype=np.float64)
    max_lm = float(np.max(slice_logmass_arr))
    if not np.isfinite(max_lm):
        return float(proposals[int(np.argmax(alpha))]["mu"][0])
    masses = np.exp(slice_logmass_arr - max_lm)
    order = np.argsort(slice_x0_arr, kind="mergesort")
    xs = slice_x0_arr[order]
    ms = masses[order]
    cdf = np.cumsum(ms)
    cdf = cdf / cdf[-1]
    idx = int(np.searchsorted(cdf, 0.95, side="left"))
    if idx <= 0:
        return float(xs[0])
    if idx >= len(xs):
        return float(xs[-1])
    c0 = float(cdf[idx - 1])
    c1 = float(cdf[idx])
    x0v = float(xs[idx - 1])
    x1v = float(xs[idx])
    if c1 <= c0 + 1e-15:
        return float(x1v)
    t = (0.95 - c0) / (c1 - c0)
    return float(x0v + t * (x1v - x0v))


def solve_spectral_fp(target: Any, dim: int) -> dict[str, Any]:
    """Deterministically estimate mean, cov, q95, and log_Z via multi-mode GH quadrature."""
    modes = _find_modes(target, dim)

    # Build per-mode proposals.
    proposals: list[dict[str, Any]] = []
    for mu, lp_mode in modes:
        cov, L, logdet = _proposal_from_mode(target, mu, dim)
        cov_inv = np.linalg.inv(cov)
        proposals.append(
            {
                "mu": mu,
                "lp_mode": lp_mode,
                "L": L,
                "cov_inv": cov_inv,
                "logdet": logdet,
            }
        )

    # Laplace mixture weights.
    log_alpha = np.array(
        [p["lp_mode"] + 0.5 * p["logdet"] + 0.5 * dim * np.log(2.0 * np.pi) for p in proposals],
        dtype=np.float64,
    )
    log_alpha = log_alpha - logsumexp(log_alpha)
    alpha = np.exp(log_alpha)

    # Quadrature order (budget-aware).
    if dim <= 2:
        order = 11
    elif dim <= 4:
        order = 7
    else:
        order = 4
    z_pts, log_w_gh = _gh_rule(order, dim)

    # Collect weighted points from all modes with partition-of-unity weighting.
    all_x: list[np.ndarray] = []
    all_logw: list[np.ndarray] = []
    for i, p in enumerate(proposals):
        x_pts = p["mu"][None, :] + z_pts @ p["L"].T
        log_p = np.asarray(target.log_prob_batch(x_pts), dtype=np.float64)
        log_q_mix = _mode_log_mixture(x_pts, proposals, log_alpha, dim)
        log_w = np.log(alpha[i] + 1e-300) + log_w_gh + log_p - log_q_mix
        all_x.append(x_pts)
        all_logw.append(log_w)

    X = np.vstack(all_x)
    logW = np.concatenate(all_logw)

    # Stabilize and normalize.
    max_lw = float(np.max(logW))
    if not np.isfinite(max_lw):
        best = proposals[int(np.argmax(alpha))]
        return {
            "mean": np.asarray(best["mu"], dtype=np.float64),
            "cov": np.linalg.inv(best["cov_inv"]),
            "q95": float(best["mu"][0]),
            "log_Z": float(best["lp_mode"]),
        }
    W = np.exp(logW - max_lw)
    Z_hat = float(np.sum(W))
    probs = W / Z_hat
    log_Z = float(max_lw + np.log(Z_hat))

    mean = np.sum(probs[:, None] * X, axis=0)
    diff = X - mean[None, :]
    cov = (diff * probs[:, None]).T @ diff
    cov = 0.5 * (cov + cov.T)

    # q95 from dedicated fine 1D marginal pass.
    q95 = _weighted_q95(target, proposals, log_alpha, alpha, dim)

    return {
        "mean": np.asarray(mean, dtype=np.float64),
        "cov": np.asarray(cov, dtype=np.float64),
        "q95": q95,
        "log_Z": log_Z,
    }
