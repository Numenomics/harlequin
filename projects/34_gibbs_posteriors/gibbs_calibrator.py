"""Baseline Gibbs Posteriors solver (Project 34).

Literature baseline: Standard Bayes (eta = 1.0, standard Gaussian log-likelihood)
sampled via vectorized MALA on misspecified regression regimes.
"""

from __future__ import annotations

import numpy as np


def sample_gibbs_posterior(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sigma_model: float = 1.0,
    seed: int = 0,
    eta: float = 1.0,
    n_chains: int = 2,
    n_steps: int = 260,
    burn_in: int = 80,
    step_size: float = 0.11,
) -> np.ndarray:
    """Standard Bayes (eta=1.0) vectorized MALA sampler returning (C, N, D)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    dim = X.shape[1]
    inv_s2 = 1.0 / (sigma_model ** 2)
    prior_prec = 0.25

    def lpg(theta_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        resid = theta_mat @ X.T - y[None, :]  # (C, N_tr)
        ll = -0.5 * inv_s2 * np.sum(resid ** 2, axis=-1)
        lp = eta * ll - 0.5 * prior_prec * np.sum(theta_mat ** 2, axis=-1)
        grad = -eta * inv_s2 * (resid @ X) - prior_prec * theta_mat
        return lp, grad

    q = rng.normal(0.0, 0.5, size=(n_chains, dim))
    lp, grad = lpg(q)
    n_keep = n_steps - burn_in
    chains = np.empty((n_chains, n_keep, dim), dtype=np.float64)

    for step in range(n_steps):
        noise = rng.normal(size=(n_chains, dim))
        q_prop = q + 0.5 * (step_size ** 2) * grad + step_size * noise
        lp_p, grad_p = lpg(q_prop)
        fwd = -0.5 / (step_size ** 2) * np.sum((q_prop - q - 0.5 * (step_size ** 2) * grad) ** 2, axis=-1)
        bwd = -0.5 / (step_size ** 2) * np.sum((q - q_prop - 0.5 * (step_size ** 2) * grad_p) ** 2, axis=-1)
        acc = np.log(rng.uniform(size=n_chains)) < (lp_p + bwd) - (lp + fwd)
        q[acc], lp[acc], grad[acc] = q_prop[acc], lp_p[acc], grad_p[acc]
        if step >= burn_in:
            chains[:, step - burn_in, :] = q

    return chains
