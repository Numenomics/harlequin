"""[MUTABLE] Baseline 1-loop (Gaussian) Laplace approximation for 94_feynman_bayes.

Finds MAP via L-BFGS-B and computes the 1-loop Gaussian Laplace estimate
for log_Z, posterior mean, and posterior marginal variances.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def estimate_feynman_bayes(target, dim: int) -> dict[str, float | np.ndarray]:
    """Return 1-loop Laplace approximation dict(log_Z, mean, var)."""

    def neg_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = target.value_and_grad(x)
        return -lp, -grad

    res = minimize(
        neg_obj,
        np.zeros(dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 100},
    )
    x_map = res.x
    lp_map, _ = target.value_and_grad(x_map)

    # Full Hessian via central finite differences of grad
    eps = 1e-4
    neg_hess = np.zeros((dim, dim), dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = target.value_and_grad(x_map + e)
        _, gm = target.value_and_grad(x_map - e)
        neg_hess[:, d] = -(gp - gm) / (2.0 * eps)
    neg_hess = 0.5 * (neg_hess + neg_hess.T)

    cov = np.linalg.inv(neg_hess)
    sign, logdet_neg_hess = np.linalg.slogdet(neg_hess)
    if sign <= 0:
        raise ValueError("Non-positive-definite Hessian at MAP")

    log_z = float(lp_map + 0.5 * dim * np.log(2.0 * np.pi) - 0.5 * logdet_neg_hess)
    return {
        "log_Z": log_z,
        "mean": x_map,
        "var": np.diag(cov),
    }
