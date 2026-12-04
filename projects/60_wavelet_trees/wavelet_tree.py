"""Literature baseline for Project 60: Wavelet Trees.

Uniform-resolution coarse box-grid Haar density approximation (zero gradients,
<= 10,000 evals) with exact normalized piecewise-constant log_q and sampling.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def fit_wavelet_tree(target, seed: int = 0) -> dict:
    """Build a uniform-grid piecewise-constant Haar density surrogate."""
    dim = int(target.dim)
    bounds = np.asarray(target.bounds, dtype=np.float64)
    lo = bounds[:, 0]
    hi = bounds[:, 1]

    # Choose uniform bins per dimension so total grid cells <= 1024
    bins_per_dim = {2: 16, 3: 6, 4: 4, 5: 3, 6: 3}.get(dim, 2)
    edges_1d = [np.linspace(lo[d], hi[d], bins_per_dim + 1) for d in range(dim)]
    centers_1d = [0.5 * (e[:-1] + e[1:]) for e in edges_1d]
    widths = np.array([e[1] - e[0] for e in edges_1d], dtype=np.float64)
    cell_vol = float(np.prod(widths))

    mesh = np.meshgrid(*centers_1d, indexing="ij")
    centers = np.stack([m.ravel() for m in mesh], axis=-1)
    n_cells = centers.shape[0]

    lp = np.asarray(target.log_prob_batch(centers), dtype=np.float64)
    # Defensive floor so no cell has zero probability
    lp_floor = np.maximum(lp, np.max(lp) - 12.0)
    log_probs = lp_floor - float(logsumexp(lp_floor))
    probs = np.exp(log_probs)
    probs /= np.sum(probs)
    log_density = log_probs - np.log(cell_vol)

    strides = np.array([bins_per_dim ** (dim - 1 - d) for d in range(dim)], dtype=np.int64)

    def sample(n: int, s: int = 0) -> np.ndarray:
        rng = np.random.default_rng(s)
        cell_idx = rng.choice(n_cells, size=n, replace=True, p=probs)
        multi_idx = np.column_stack([(cell_idx // strides[d]) % bins_per_dim for d in range(dim)])
        jitter = rng.uniform(-0.5, 0.5, size=(n, dim)) * widths[None, :]
        return lo[None, :] + (multi_idx + 0.5) * widths[None, :] + jitter

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        in_box = np.all((arr >= lo[None, :]) & (arr <= hi[None, :]), axis=-1)
        rel = np.clip((arr - lo[None, :]) / widths[None, :], 0.0, bins_per_dim - 1e-9)
        multi_idx = np.floor(rel).astype(np.int64)
        flat_idx = multi_idx @ strides
        out = log_density[flat_idx]
        return np.where(in_box, out, -np.inf)

    return {"sample": sample, "log_q": log_q}
