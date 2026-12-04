"""[MUTABLE] Baseline short-burst MALA/ULA snapshot Gaussian + Student-t IS proposal.

Replace this with Koopman-Operator Spectral Samplers: run a short burst of
Langevin/HMC steps (<= 1,000 gradient evals via ``CountedTarget``), fit a
finite-dimensional Koopman matrix ``K`` via Extended Dynamic Mode Decomposition
(EDMD), extract the leading stationary eigenmode (``lambda ~ 1``), and build a
normalized proposal ``(samples, log_q, log_q_fn)`` for exact importance-sampling
polishing.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from shared.gates import CountedTarget


def _log_mv_gaussian(x: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> np.ndarray:
    d = x.shape[1]
    diff = (x - mean[None, :]).T
    sol = np.linalg.solve(chol, diff)
    quad = np.sum(sol**2, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return -0.5 * (d * np.log(2.0 * np.pi) + log_det + quad)


def _log_mv_student_t(x: np.ndarray, mean: np.ndarray, chol: np.ndarray, df: float) -> np.ndarray:
    d = x.shape[1]
    diff = (x - mean[None, :]).T
    sol = np.linalg.solve(chol, diff)
    quad = np.sum(sol**2, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    log_c = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * np.log(df * np.pi) - 0.5 * log_det
    return log_c - 0.5 * (df + d) * np.log1p(quad / df)


def koopman_importance_sample(
    target: CountedTarget,
    dim: int,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit a proposal within <= 1,000 gradient evals and return ``(samples, log_q, log_q_fn)``."""
    rng = np.random.default_rng(seed)

    n_chains = 5
    n_steps = 180  # 5 * (1 + 180) = 905 <= 1,000 grad evals
    step_size = 0.08
    snapshots: list[np.ndarray] = []

    for _ in range(n_chains):
        x = rng.normal(0.0, 1.0, size=dim)
        lp_x, grad_x = target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        lp_x_f = float(lp_x)
        g_x = np.asarray(grad_x, dtype=np.float64)

        for step in range(n_steps):
            g_norm = float(np.linalg.norm(g_x))
            g_clipped = g_x * min(1.0, 10.0 / max(g_norm, 1e-12))
            drift_f = x + 0.5 * step_size * g_clipped
            x_prop = drift_f + np.sqrt(step_size) * rng.standard_normal(dim)

            lp_p, grad_p = target.value_and_grad(jnp.asarray(x_prop, dtype=jnp.float64))
            lp_p_f = float(lp_p)
            g_p = np.asarray(grad_p, dtype=np.float64)

            if np.isfinite(lp_p_f) and np.all(np.isfinite(g_p)):
                gp_norm = float(np.linalg.norm(g_p))
                gp_clipped = g_p * min(1.0, 10.0 / max(gp_norm, 1e-12))
                drift_b = x_prop + 0.5 * step_size * gp_clipped
                log_q_f = -0.5 * float(np.sum((x_prop - drift_f) ** 2)) / step_size
                log_q_b = -0.5 * float(np.sum((x - drift_b) ** 2)) / step_size
                log_alpha = (lp_p_f + log_q_b) - (lp_x_f + log_q_f)
                if np.log(rng.uniform()) < min(0.0, log_alpha):
                    x = x_prop
                    lp_x_f = lp_p_f
                    g_x = g_p

            if step >= n_steps // 3:
                snapshots.append(x.copy())

    pts = np.asarray(snapshots, dtype=np.float64)
    mean = np.mean(pts, axis=0)
    cov = np.cov(pts, rowvar=False) + 0.15 * np.eye(dim)
    chol = np.linalg.cholesky(cov)

    df = 4.0
    n_g = n_samples // 2
    n_t = n_samples - n_g

    z_g = rng.standard_normal((n_g, dim))
    s_g = mean[None, :] + z_g @ chol.T

    z_t = rng.standard_normal((n_t, dim))
    chi2 = rng.chisquare(df, size=(n_t, 1))
    s_t = mean[None, :] + (z_t @ chol.T) / np.sqrt(chi2 / df)

    samples = np.vstack([s_g, s_t])
    samples = samples[rng.permutation(n_samples)]

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        lp_g = _log_mv_gaussian(x_arr, mean, chol) + np.log(0.5)
        lp_t = _log_mv_student_t(x_arr, mean, chol, df) + np.log(0.5)
        return logsumexp(np.column_stack([lp_g, lp_t]), axis=1)

    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
