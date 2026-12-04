"""Literature baseline for Project 52: Tropical Polytopes.

Simple Laplace Gaussian Importance Sampling around the numerical MAP estimate.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def fit_tropical_approx(target, seed: int = 0) -> dict:
    """Fit a Laplace Gaussian proposal and return exact sample/log_q callables."""
    dim = int(target.dim)

    def neg_lp(x: np.ndarray) -> float:
        return -float(target.log_prob(x))

    res = minimize(neg_lp, np.zeros(dim, dtype=np.float64), method="BFGS", options={"maxiter": 40})
    mu = np.asarray(res.x, dtype=np.float64)

    # Estimate diagonal curvature via wide central finite differences for stability on piecewise-linear targets
    eps = 0.5
    lp0 = float(target.log_prob(mu))
    prec_diag = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        lp_p = float(target.log_prob(mu + e))
        lp_m = float(target.log_prob(mu - e))
        h = -(lp_p - 2.0 * lp0 + lp_m) / (eps**2)
        prec_diag[d] = max(float(h), 0.25)

    scales = np.maximum(1.0 / np.sqrt(prec_diag), 0.7)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - float(np.sum(np.log(scales)))

    def sample(n: int, s: int = 0) -> np.ndarray:
        rng = np.random.default_rng(s)
        return mu[None, :] + rng.normal(0.0, 1.0, size=(n, dim)) * scales[None, :]

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        z = (arr - mu[None, :]) / scales[None, :]
        return log_norm - 0.5 * np.sum(z**2, axis=-1)

    return {"sample": sample, "log_q": log_q}
