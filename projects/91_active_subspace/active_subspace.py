"""[MUTABLE] Baseline diagonal Laplace IS for 91_active_subspace.

Finds MAP via L-BFGS / gradient ascent and constructs a full-dimensional
diagonal Laplace Gaussian proposal with exact normalized log_q.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def fit_and_sample_active_subspace(
    target,
    dim: int,
    n_samples: int = 2000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit full-dimensional diagonal Laplace proposal and draw IS samples."""
    rng = np.random.default_rng(seed)

    def neg_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = target.value_and_grad(x)
        return -lp, -grad

    res = minimize(
        neg_obj,
        np.zeros(dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 60},
    )
    mu = res.x

    # Diagonal Hessian estimate via central finite differences of gradient
    eps = 1e-4
    diag_prec = np.ones(dim, dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        curv = -(gp[d] - gm[d]) / (2.0 * eps)
        diag_prec[d] = max(float(curv), 0.1)

    std = 1.0 / np.sqrt(diag_prec)
    z = rng.normal(0.0, 1.0, size=(n_samples, dim))
    samples = mu[None, :] + z * std[None, :]
    log_q = -0.5 * np.sum(z**2, axis=-1) - np.sum(np.log(std)) - 0.5 * dim * np.log(2.0 * np.pi)
    return samples, log_q
