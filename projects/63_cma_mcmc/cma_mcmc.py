"""Literature baseline for Project 63: CMA-MCMC.

Affine-Invariant Ensemble Sampler (emcee two-group red/blue stretch move)
with zero autodiff calls (allow_grad=False).
"""

from __future__ import annotations

import numpy as np


def sample_cma_mcmc(target, seed: int = 0) -> np.ndarray:
    """Run two-group red/blue affine-invariant stretch moves on an ensemble."""
    dim = int(target.dim)
    n_walkers = max(32, 2 * dim)
    if n_walkers % 2 != 0:
        n_walkers += 1
    half = n_walkers // 2
    n_burn = 650
    n_samples = 350
    a = 2.0

    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_walkers, dim))
    lp = np.asarray(target.log_prob_batch(x), dtype=np.float64)

    chains = np.empty((n_walkers, n_samples, dim), dtype=np.float64)
    groups = [(np.arange(0, half), np.arange(half, n_walkers)), (np.arange(half, n_walkers), np.arange(0, half))]

    for it in range(n_burn + n_samples):
        for active, comp in groups:
            partner = comp[rng.integers(0, half, size=half)]
            u = rng.uniform(0.0, 1.0, size=half)
            z = ((a - 1.0) * u + 1.0) ** 2 / a
            prop = x[partner] + z[:, None] * (x[active] - x[partner])
            lp_prop = np.asarray(target.log_prob_batch(prop), dtype=np.float64)

            log_acc = (dim - 1) * np.log(z) + (lp_prop - lp[active])
            accept = np.log(rng.uniform(0.0, 1.0, size=half)) < log_acc
            x[active[accept]] = prop[accept]
            lp[active[accept]] = lp_prop[accept]

        if it >= n_burn:
            chains[:, it - n_burn, :] = x

    return chains
