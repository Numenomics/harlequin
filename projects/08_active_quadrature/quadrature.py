"""Mutable solver for 08_active_quadrature: Active Bayesian Quadrature & QMC."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, qmc

from shared.gates import MeteredTarget


def estimate_functionals(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_points: int = 512,
    proposal_scale: float = 2.5,
) -> dict[str, np.ndarray | float]:
    """Standard Sobol QMC importance sampling (<= 1,000 target evaluations)."""
    sobol = qmc.Sobol(d=dim, scramble=True, seed=seed)
    u = sobol.random(n=n_points)
    u = np.clip(u, 1e-6, 1.0 - 1e-6)
    samples = proposal_scale * norm.ppf(u)  # (N, D)

    log_q = -0.5 * np.sum((samples / proposal_scale) ** 2, axis=-1) - dim * np.log(
        proposal_scale * np.sqrt(2.0 * np.pi)
    )

    lp_vmap = jax.jit(jax.vmap(metered_target.log_prob))
    log_p = np.asarray(lp_vmap(jnp.asarray(samples, dtype=jnp.float64)), dtype=np.float64)

    log_w = log_p - log_q
    log_z = float(logsumexp(log_w) - np.log(n_points))
    w = np.exp(log_w - logsumexp(log_w))

    est_mean = np.sum(w[:, None] * samples, axis=0)
    est_var = np.sum(w[:, None] * (samples - est_mean[None, :]) ** 2, axis=0)

    # Weighted 95th percentile per coordinate
    est_q95 = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        order = np.argsort(samples[:, d])
        cdf = np.cumsum(w[order])
        idx = int(np.searchsorted(cdf, 0.95))
        idx = min(idx, n_points - 1)
        est_q95[d] = samples[order[idx], d]

    return {
        "mean": est_mean,
        "var": est_var,
        "q95": est_q95,
        "log_Z": log_z,
    }
