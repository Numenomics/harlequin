"""Skew-gated precision-weighted subposterior fusion.

Product-posterior fusion via Consensus Monte Carlo (Scott et al. 2016) with a
shard-level skewness gate: when shard draws are visibly skewed, the global
covariance of each shard underestimates the concentration of that shard's
density around the joint product mode (the product sits on the steep flank of
each skewed subposterior), so the fused product is systematically too wide.
A bounded per-shard precision boost proportional to the shard's measured
skewness corrects this, while leaving near-symmetric shards at the exact
Gaussian consensus solution.

This is the mutable solver file for ``projects/14_subposterior_fusion/``.
"""

from __future__ import annotations

import numpy as np

# Skewness-gate hyperparameters (calibrated on held_in problems only).
_SKEW_GAIN = 5.0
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

    if n_shard < n_out:
        # Cycle/wrap shard indices if N_s < n_out
        idx = np.arange(n_out) % n_shard
        draws = arr[:, idx, :]
    else:
        draws = arr[:, :n_out, :]

    precisions = np.empty((k_shards, dim, dim), dtype=np.float64)
    weighted_sum = np.zeros((n_out, dim), dtype=np.float64)

    for k in range(k_shards):
        cov_k = np.cov(arr[k], rowvar=False)
        if cov_k.ndim == 0:
            cov_k = np.array([[float(cov_k)]], dtype=np.float64)
        cov_k = 0.5 * (cov_k + cov_k.T) + 1e-6 * np.eye(dim)
        prec_k = np.linalg.inv(cov_k)

        # Skewness gate: mean absolute marginal skew of this shard's draws,
        # sample-noise de-emphasized via a saturating hinge.
        xk = arr[k] - arr[k].mean(axis=0)
        m2 = np.mean(xk**2, axis=0)
        skew = np.mean(xk**3, axis=0) / np.maximum(m2**1.5, 1e-300)
        gate = min(float(np.mean(np.abs(skew))), _SKEW_SAT)
        boost = 1.0 + _SKEW_GAIN * gate

        precisions[k] = boost * prec_k
        weighted_sum += draws[k] @ precisions[k].T

    total_prec = np.sum(precisions, axis=0)
    fused = np.linalg.solve(total_prec, weighted_sum.T).T
    return fused
