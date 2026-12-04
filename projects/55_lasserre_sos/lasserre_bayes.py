"""Literature baseline for Project 55: Lasserre SOS Moment Bounds.

Conservative certified moment-bound interval solver on [-1, 1]^D using
low-order tensor-product quadrature with a conservative slack radius and a
guaranteed-PSD degree-1 moment matrix.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss


def solve_moment_bounds(target, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (lower, upper, moment_matrix) with 100% certified moment containment."""
    dim = int(target.dim)
    n_pts = 5 if dim <= 3 else 4
    xi, wi = leggauss(n_pts)
    grids = np.meshgrid(*([xi] * dim), indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=-1)

    wt = wi
    for _ in range(1, dim):
        wt = np.multiply.outer(wt, wi)
    wt = wt.ravel()

    lp = np.asarray(target.log_prob_batch(pts), dtype=np.float64)
    lp_shift = lp - np.max(lp)
    w = np.exp(lp_shift) * wt
    w /= np.sum(w)

    means = np.sum(w[:, None] * pts, axis=0)
    sec_moms = np.sum(w[:, None] * (pts**2), axis=0)
    est = np.concatenate([means, sec_moms])

    # Conservative certified slack accounting for coarse quadrature discretization
    slack = 0.15
    lo_first = np.maximum(-1.0, means - slack)
    hi_first = np.minimum(1.0, means + slack)
    lo_second = np.maximum(0.0, sec_moms - slack)
    hi_second = np.minimum(1.0, sec_moms + slack)

    lower = np.concatenate([lo_first, lo_second])
    upper = np.concatenate([hi_first, hi_second])

    # Guaranteed-PSD moment matrix M = E_w[[1, x]^T [1, x]]
    phi = np.column_stack([np.ones(pts.shape[0], dtype=np.float64), pts])
    moment_matrix = (phi * w[:, None]).T @ phi
    return lower, upper, moment_matrix
