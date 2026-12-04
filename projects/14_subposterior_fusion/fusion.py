"""Baseline subposterior fusion via Gaussian Consensus Monte Carlo (Scott et al. 2016).

This is the mutable solver file for ``projects/14_subposterior_fusion/``.
"""

from __future__ import annotations

import numpy as np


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
        precisions[k] = prec_k
        weighted_sum += draws[k] @ prec_k.T

    total_prec = np.sum(precisions, axis=0)
    fused = np.linalg.solve(total_prec, weighted_sum.T).T
    return fused
