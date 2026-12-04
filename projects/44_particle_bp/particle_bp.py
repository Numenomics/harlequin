"""Baseline Particle Belief Propagation solver (Project 44).

Literature baseline: Mean-field independent factor approximation on a
chain/grid pairwise graphical model.
"""

from __future__ import annotations

import numpy as np


def run_particle_bp(
    target,
    n_chains: int = 4,
    n_samples: int = 500,
    seed: int = 0,
    n_sweeps: int = 20,
) -> np.ndarray:
    """Fit mean-field factorized Gaussian q(x) = prod_i N(m_i, v_i) and sample."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    m = np.zeros(dim, dtype=np.float64)
    v = 1.0 / target.node_prec

    for _ in range(n_sweeps):
        for i in range(dim):
            m[i] = (target.h[i] + float(target.J[i] @ m)) / target.node_prec[i]

    std = np.sqrt(v)
    return m[None, None, :] + rng.normal(size=(n_chains, n_samples, dim)) * std[None, None, :]
