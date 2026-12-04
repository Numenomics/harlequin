"""[MUTABLE] Baseline isotropic Gaussian Perturb-and-MAP for 97_perturb_map.

Finds MAP and constructs an isotropic Gaussian Perturb-and-MAP proposal
around MAP with exact normalized log_q.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def fit_and_sample_perturb_map(
    target,
    dim: int,
    n_samples: int = 1500,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit isotropic Gaussian Perturb-and-MAP proposal with exact log_q."""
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

    # Isotropic curvature at MAP
    eps = 1e-4
    diag_curv = np.zeros(dim, dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        diag_curv[d] = max(-(gp[d] - gm[d]) / (2.0 * eps), 0.25)

    iso_std = float(np.clip(1.0 / np.sqrt(np.mean(diag_curv)), 0.3, 2.0))
    z = rng.normal(0.0, 1.0, size=(n_samples, dim))
    samples = mu[None, :] + iso_std * z
    log_q = (
        -0.5 * np.sum(z**2, axis=-1)
        - dim * np.log(iso_std)
        - 0.5 * dim * np.log(2.0 * np.pi)
    )
    return samples, log_q
