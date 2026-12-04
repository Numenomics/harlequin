"""Skew-gated product fusion with low-discrepancy product-Gaussian sampling.

Full-data product posterior fusion from K shard subposteriors, improved over
plain Gaussian Consensus MC (Scott et al. 2016) in two ways:

1. Skew-gated precision boost: when shard draws are visibly skewed, each
   shard's global covariance overestimates the width of the density region
   that determines the product posterior's typical set (the product mode sits
   on the steep flank of every skewed subposterior), so the fused product is
   systematically too wide and its location is pulled off.  A bounded
   per-shard precision boost, proportional to a sample-noise-floored skewness
   gate, corrects this; near-symmetric shards receive exactly the Gaussian
   consensus solution.

2. Low-discrepancy sampling: fused draws are drawn i.i.d.-equivalently from
   the product Gaussian N(mu_prod, (sum c_k P_k)^-1) using a scrambled Sobol
   sequence mapped through the inverse normal CDF, which reduces Monte Carlo
   noise of the emitted draw set (sliced Wasserstein and tail quantiles)
   relative to pseudo-random draws.

This is the mutable solver file for ``projects/14_subposterior_fusion/``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

# Skewness-gate hyperparameters (calibrated on held_in problems only).
_SKEW_GAIN = 0.4
_SKEW_FLOOR = 0.08  # ~1.5x sampling SE of |skew| at N_s = 2000
_SKEW_SAT = 0.25


def fuse_subposteriors(shards: np.ndarray, n_out: int = 2000) -> np.ndarray:
    """Fuse K shard subposterior draw arrays into N_out full-posterior draws.

    Args:
        shards: Array of shape ``(K, N_s, D)`` containing draws from K shards.
        n_out: Number of fused draws to return (default ``2000``).

    Returns:
        Array of shape ``(n_out, D)`` approximating the full-data posterior.
    """
    arr = np.asarray(shards, dtype=np.float64)
    k_shards, n_shard, dim = arr.shape

    precisions = np.empty((k_shards, dim, dim), dtype=np.float64)
    means = np.empty((k_shards, dim), dtype=np.float64)

    for k in range(k_shards):
        x = arr[k]
        cov_k = np.cov(x, rowvar=False)
        if cov_k.ndim == 0:
            cov_k = np.array([[float(cov_k)]], dtype=np.float64)
        cov_k = 0.5 * (cov_k + cov_k.T) + 1e-6 * np.eye(dim)

        # Skewness gate: mean absolute marginal skew of this shard's draws,
        # floored at the sampling-noise scale of the skew statistic.
        xc = x - x.mean(axis=0)
        m2 = np.mean(xc**2, axis=0)
        skew = np.mean(xc**3, axis=0) / np.maximum(m2**1.5, 1e-300)
        g = float(np.mean(np.abs(skew)))
        gate = min(max((g - _SKEW_FLOOR) / (_SKEW_SAT - _SKEW_FLOOR), 0.0), 1.0)

        precisions[k] = (1.0 + _SKEW_GAIN * gate) * np.linalg.inv(cov_k)
        means[k] = x.mean(axis=0)

    total_prec = precisions.sum(axis=0)
    cov_f = np.linalg.inv(total_prec)
    cov_f = 0.5 * (cov_f + cov_f.T)
    mu_prod = np.linalg.solve(total_prec, np.einsum("kij,kj->i", precisions, means))

    # Low-discrepancy normal draws (scrambled Sobol), power-of-two sized then
    # trimmed; fall back to pseudo-random normals if QMC is unavailable.
    try:
        n_qmc = 1 << int(np.ceil(np.log2(max(n_out, 2))))
        engine = qmc.Sobol(d=dim, scramble=True, seed=0)
        u = engine.random(n_qmc)[:n_out]
        z = ndtri(np.clip(u, 1e-12, 1.0 - 1e-12))
    except Exception:
        z = np.random.default_rng(0).standard_normal((n_out, dim))

    chol = np.linalg.cholesky(cov_f + 1e-12 * np.eye(dim))
    return mu_prod + z @ chol.T
