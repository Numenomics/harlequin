"""Baseline Active SBI: 3-round Truncated Sequential NPE (TSNPE).

Uses a polynomial-feature conditional Gaussian density estimator (ridge
regression for conditional mean + residual covariance) across 3 sequential
rounds within a strict <= 2,000 simulator-call budget.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _poly_features(x: np.ndarray) -> np.ndarray:
    """Degree-2 polynomial features for (N, D) observations."""
    n, d = x.shape
    feats = [np.ones((n, 1), dtype=np.float64), x, x ** 2]
    if d > 1:
        cross = []
        for i in range(d):
            for j in range(i + 1, d):
                cross.append((x[:, i] * x[:, j])[:, None])
        if cross:
            feats.extend(cross)
    return np.hstack(feats)


def _fit_conditional_gaussian(
    theta: np.ndarray,
    x: np.ndarray,
    weights: np.ndarray | None = None,
    ridge: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    Phi = _poly_features(x)
    if weights is not None:
        sw = np.sqrt(weights)[:, None]
        Phi_w = Phi * sw
        th_w = theta * sw
    else:
        Phi_w = Phi
        th_w = theta

    p = Phi_w.shape[1]
    A = Phi_w.T @ Phi_w + ridge * np.eye(p)
    B = Phi_w.T @ th_w
    W = np.linalg.solve(A, B)
    resid = th_w - Phi_w @ W
    denom = float(np.sum(weights)) if weights is not None else float(len(theta))
    cov = (resid.T @ resid) / max(denom - 1.0, 1.0) + 1e-4 * np.eye(theta.shape[1])
    return W, cov


def fit_tsnpe(
    sim_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    prior_sample_fn: Callable[[int, np.random.Generator], np.ndarray],
    x_obs: np.ndarray,
    theta_dim: int,
    max_calls: int = 2000,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]]:
    """Run 3-round TSNPE and return (post_samples, log_q, global_estimator)."""
    rng = np.random.default_rng(seed)
    round_budgets = [800, 600, 600]
    assert sum(round_budgets) <= max_calls

    all_theta: list[np.ndarray] = []
    all_x: list[np.ndarray] = []

    # Round 1: Prior draws
    th1 = prior_sample_fn(round_budgets[0], rng)
    x1 = sim_fn(th1, rng)
    all_theta.append(th1)
    all_x.append(x1)

    W_global, cov_global = _fit_conditional_gaussian(th1, x1)
    L_global = np.linalg.cholesky(cov_global)

    phi_obs = _poly_features(x_obs[None, :])[0]
    mu_obs = phi_obs @ W_global
    L_obs = L_global.copy()

    # Rounds 2 & 3: Truncated Sequential proposals around x_obs
    for n_r in round_budgets[1:]:
        z = rng.normal(size=(n_r, theta_dim))
        # TSNPE truncation to 99% HPD ball (||z|| <= 3.0)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        z = np.where(norms > 3.0, z * (3.0 / np.maximum(norms, 1e-8)), z)
        th_r = mu_obs[None, :] + z @ L_obs.T
        x_r = sim_fn(th_r, rng)
        all_theta.append(th_r)
        all_x.append(x_r)

        th_cat = np.vstack(all_theta)
        x_cat = np.vstack(all_x)

        # Local kernel-weighted fit around x_obs for sharp posterior at x_obs
        dists = np.linalg.norm(x_cat - x_obs[None, :], axis=1)
        bw = max(float(np.percentile(dists, 45)), 0.25)
        w_loc = np.exp(-0.5 * (dists / bw) ** 2)
        W_obs, cov_obs = _fit_conditional_gaussian(th_cat, x_cat, weights=w_loc)
        mu_obs = phi_obs @ W_obs
        L_obs = np.linalg.cholesky(cov_obs)

    # Final global estimator for TARP/SBC calibration (unweighted on round-1 prior)
    # Using round-1 global fit preserves prior-amortized calibration
    def global_estimator(x_query: np.ndarray, n_draws: int, q_rng: np.random.Generator) -> np.ndarray:
        phi_q = _poly_features(x_query[None, :])[0]
        mu_q = phi_q @ W_global
        z_q = q_rng.normal(size=(n_draws, theta_dim))
        return mu_q[None, :] + z_q @ L_global.T

    # Draw final posterior samples at x_obs
    z_out = rng.normal(size=(n_samples, theta_dim))
    post_samples = mu_obs[None, :] + z_out @ L_obs.T
    _, log_det_cov = np.linalg.slogdet(L_obs @ L_obs.T)
    log_q = -0.5 * np.sum(z_out ** 2, axis=-1) - 0.5 * log_det_cov - 0.5 * theta_dim * np.log(2.0 * np.pi)
    return post_samples, log_q, global_estimator
