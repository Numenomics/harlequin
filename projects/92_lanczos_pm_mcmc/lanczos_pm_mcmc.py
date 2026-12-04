"""[MUTABLE] Baseline exact-Cholesky RWMH for 92_lanczos_pm_mcmc.

Uses exact Cholesky log_prob(theta) with adaptive isotropic Random-Walk
Metropolis-Hastings during warmup.
"""

from __future__ import annotations

import numpy as np


def run_chains(
    target,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 150,
    n_samples: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Run exact-Cholesky RWMH on GP hyperparameter posterior."""
    rng = np.random.default_rng(seed)
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        theta = rng.normal(0.0, 0.3, size=dim)
        lp = target.log_prob(theta)
        step = 0.6 / np.sqrt(max(dim, 1))
        total = n_warmup + n_samples

        for it in range(total):
            prop = theta + step * rng.normal(size=dim)
            lp_prop = target.log_prob(prop)
            if np.log(rng.uniform()) < (lp_prop - lp):
                theta = prop
                lp = lp_prop
                acc = 1.0
            else:
                acc = 0.0

            if it < n_warmup:
                step *= np.exp(0.05 * (acc - 0.35))
                step = float(np.clip(step, 1e-3, 3.0))
            else:
                chains[c, it - n_warmup] = theta

    return chains
