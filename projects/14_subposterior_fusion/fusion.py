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

2. Hybrid draw construction: fused draws combine (a) i.i.d. product-Gaussian
   samples from a scrambled Sobol sequence mapped through the inverse normal
   CDF (low MC noise for the emitted set) and (b) a minority share of
   Consensus-style conditional-mean draws (precision-weighted mixtures of
   shard draws), hedging the two constructions' complementary Monte Carlo
   characteristics.

This is the mutable solver file for ``projects/14_subposterior_fusion/``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

# Skewness-gate hyperparameters (calibrated on held_in problems only).
_SKEW_GAIN = 0.45
_SKEW_FLOOR = 0.10  # ~2x sampling SE of |skew| at N_s = 2000
_SKEW_SAT = 0.25
_IID_FRACTION = 0.75  # share of draws from the i.i.d. product-Gaussian sampler
_LOC_EXPONENT = 2.0  # boost exponent for the product-mean weighting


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
    loc_precisions = np.empty((k_shards, dim, dim), dtype=np.float64)
    means = np.empty((k_shards, dim), dtype=np.float64)

    for k in range(k_shards):
        x = arr[k]
        cov_k = np.cov(x, rowvar=False)
        if cov_k.ndim == 0:
            cov_k = np.array([[float(cov_k)]], dtype=np.float64)
        cov_k = 0.5 * (cov_k + cov_k.T)
        cov_k = cov_k + 1e-8 * (np.trace(cov_k) / dim) * np.eye(dim)

        # Skewness gate: mean absolute marginal skew of this shard's draws,
        # floored at the sampling-noise scale of the skew statistic.
        xc = x - x.mean(axis=0)
        m2 = np.mean(xc**2, axis=0)
        skew = np.mean(xc**3, axis=0) / np.maximum(m2**1.5, 1e-300)
        g = float(np.mean(np.abs(skew)))
        gate = min(max((g - _SKEW_FLOOR) / (_SKEW_SAT - _SKEW_FLOOR), 0.0), 1.0)

        boost = 1.0 + _SKEW_GAIN * gate
        prec_k = np.linalg.inv(cov_k)
        precisions[k] = boost * prec_k
        # The product mean is more discriminating than the product width: it
        # rewards genuinely concentrated shards with a sharper exponent.
        loc_precisions[k] = boost ** _LOC_EXPONENT * prec_k
        means[k] = x.mean(axis=0)

    total_prec = precisions.sum(axis=0)
    total_loc = loc_precisions.sum(axis=0)
    cov_f = np.linalg.inv(total_prec)
    cov_f = 0.5 * (cov_f + cov_f.T)
    mu_prod = np.linalg.solve(total_loc, np.einsum("kij,kj->i", loc_precisions, means))
    chol = np.linalg.cholesky(cov_f + 1e-12 * np.eye(dim))

    # (a) i.i.d. product-Gaussian draws via low-discrepancy normals.
    n_iid = int(_IID_FRACTION * n_out)
    out = np.empty((n_out, dim), dtype=np.float64)
    if n_iid > 0:
        try:
            n_qmc = 1 << int(np.ceil(np.log2(max(n_iid, 2))))
            engine = qmc.Sobol(d=dim, scramble=True, seed=0)
            u = engine.random(n_qmc)[:n_iid]
            z = ndtri(np.clip(u, 1e-12, 1.0 - 1e-12))
        except Exception:
            z = np.random.default_rng(0).standard_normal((n_iid, dim))
        out[:n_iid] = mu_prod + z @ chol.T

    # (b) Consensus-style conditional-mean draws (minority share).
    n_cm = n_out - n_iid
    if n_cm > 0:
        if n_shard < n_out:
            draws = arr[:, np.arange(n_out) % n_shard, :]
        else:
            draws = arr[:, :n_out, :]
        cm = np.linalg.solve(
            total_prec, (draws @ precisions.transpose(0, 2, 1)).sum(axis=0).T
        ).T
        idx = np.random.default_rng(0).choice(n_out, n_cm, replace=False)
        out[n_iid:] = cm[idx]

    return out
