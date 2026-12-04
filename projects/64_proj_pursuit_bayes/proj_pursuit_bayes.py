"""Literature baseline for Project 64: Projection Pursuit Bayes.

Single-step mean-field Gaussian Laplace VI (<= 2,000 total evals including IS)
+ exact normalized log_q.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def fit_proj_pursuit(target, seed: int = 0) -> dict:
    """Fit a mean-field Gaussian Laplace VI proposal and return sample/log_q."""
    dim = int(target.dim)

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = target.value_and_grad(x)
        return -float(lp), -np.asarray(g, dtype=np.float64)

    res = minimize(
        obj_and_grad,
        np.zeros(dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 25, "ftol": 1e-5},
    )
    mu = np.asarray(res.x, dtype=np.float64)

    # Diagonal Hessian at mode for mean-field Gaussian scales
    eps = 1e-2
    prec_diag = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        h = -float(gp[d] - gm[d]) / (2.0 * eps)
        prec_diag[d] = max(h, 0.25)

    scales = np.maximum(1.0 / np.sqrt(prec_diag), 0.5)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - float(np.sum(np.log(scales)))

    def sample(n: int, s: int = 0) -> np.ndarray:
        rng = np.random.default_rng(s)
        return mu[None, :] + rng.normal(0.0, 1.0, size=(n, dim)) * scales[None, :]

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        z = (arr - mu[None, :]) / scales[None, :]
        return log_norm - 0.5 * np.sum(z**2, axis=-1)

    return {"sample": sample, "log_q": log_q}
