"""Baseline post-hoc importance-sampling proposal repair (Defensive Student-t + MMIS).

This is the mutable solver file for ``projects/23_posthoc_repair/``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from shared.gates import CountedTarget


@dataclass
class StudentTProposal:
    """Multivariate Student-t proposal distribution ``t_df(loc, scale_tril)``."""

    loc: np.ndarray
    scale_tril: np.ndarray
    inv_scale_tril: np.ndarray
    log_det_scale: float
    df: float

    def sample(self, key: jax.Array, n: int) -> np.ndarray:
        dim = self.loc.shape[0]
        k1, k2 = jax.random.split(key)
        z = np.asarray(jax.random.normal(k1, shape=(n, dim)), dtype=np.float64)
        # chi2(df) = 2 * Gamma(df/2, 1)
        g = np.asarray(
            jax.random.gamma(k2, self.df / 2.0, shape=(n, 1)), dtype=np.float64
        )
        chi2 = np.maximum(2.0 * g, 1e-12)
        scale_factor = np.sqrt(self.df / chi2)
        return self.loc[None, :] + (z @ self.scale_tril.T) * scale_factor

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        x = np.asarray(theta, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        dim = self.loc.shape[0]
        diff = (x - self.loc[None, :]) @ self.inv_scale_tril.T
        maha2 = np.sum(diff**2, axis=-1)

        log_norm = (
            gammaln(0.5 * (self.df + dim))
            - gammaln(0.5 * self.df)
            - 0.5 * dim * np.log(self.df * np.pi)
            - self.log_det_scale
        )
        lp = log_norm - 0.5 * (self.df + dim) * np.log1p(maha2 / self.df)
        return lp[0] if single else lp


def _make_student_t(loc: np.ndarray, cov: np.ndarray, df: float) -> StudentTProposal:
    dim = loc.shape[0]
    cov_reg = 0.5 * (cov + cov.T) + 1e-6 * np.eye(dim)
    scale_tril = np.linalg.cholesky(cov_reg)
    inv_scale_tril = np.linalg.inv(scale_tril)
    log_det = float(np.sum(np.log(np.diag(scale_tril))))
    return StudentTProposal(
        loc=loc,
        scale_tril=scale_tril,
        inv_scale_tril=inv_scale_tril,
        log_det_scale=log_det,
        df=df,
    )


def repair_proposal(
    mean: np.ndarray,
    cov: np.ndarray,
    scale_tril: np.ndarray,
    target: CountedTarget,
    rng_key: jax.Array,
) -> StudentTProposal:
    """Repair a broken Gaussian approximation using 1-step Student-t MMIS.

    Args:
        mean: Broken Gaussian mean of shape ``(D,)``.
        cov: Broken Gaussian covariance of shape ``(D, D)``.
        scale_tril: Cholesky factor of ``cov`` of shape ``(D, D)``.
        target: ``CountedTarget`` with ``max_evals = 500``.
        rng_key: JAX PRNG key.

    Returns:
        Normalized proposal object exposing ``sample(key, n)`` and ``log_prob(theta)``.
    """
    del scale_tril  # Recomputed with regularization after moment matching
    dim = mean.shape[0]
    df = 5.0

    # Start with an inflated Student-t around the broken Gaussian
    init_prop = _make_student_t(mean, 2.25 * cov, df=df)

    # Use half the budget (250 evals) for a 1-step Moment-Matching IS update
    n_fit = min(200, (target.max_evals or 500) // 2)
    draws = init_prop.sample(rng_key, n_fit)
    log_q = init_prop.log_prob(draws)

    log_p = np.empty(n_fit, dtype=np.float64)
    for i in range(n_fit):
        log_p[i] = float(target.log_prob(jnp.asarray(draws[i])))

    log_w = log_p - log_q
    valid = np.isfinite(log_w)
    if np.sum(valid) < max(10, dim + 2):
        return init_prop

    lw_valid = log_w[valid]
    lw_norm = lw_valid - logsumexp(lw_valid)
    w = np.exp(lw_norm)
    x_valid = draws[valid]

    new_mean = np.sum(w[:, None] * x_valid, axis=0)
    centered = x_valid - new_mean[None, :]
    new_cov = (centered * w[:, None]).T @ centered

    # Shrinkage blend with inflated initial covariance to prevent collapse
    ess_est = 1.0 / np.sum(w**2)
    alpha = min(0.7, ess_est / (ess_est + 10.0))
    blended_cov = alpha * new_cov + (1.0 - alpha) * (2.25 * cov)
    blended_mean = alpha * new_mean + (1.0 - alpha) * mean

    return _make_student_t(blended_mean, blended_cov, df=df)
