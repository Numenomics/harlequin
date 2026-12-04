"""Literature baseline for Project 61: General INLA.

Global joint Laplace approximation over all parameters: L-BFGS-B MAP mode
search + finite-difference Hessian at the mode, returning Gaussian marginals
(mean, var, q05, q95).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize


def fit_general_inla(target, seed: int = 0) -> dict[str, np.ndarray]:
    """Compute global joint Laplace marginal estimates."""
    dim = int(target.dim)

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return -float(lp), -np.asarray(grad, dtype=np.float64)

    res = minimize(
        obj_and_grad,
        np.zeros(dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 80, "ftol": 1e-6},
    )
    mu = np.asarray(res.x, dtype=np.float64)

    # Central finite-difference Hessian of -log_p around MAP
    eps = 1e-3
    hess = np.zeros((dim, dim), dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        gp = np.asarray(target.grad_log_prob(jnp.asarray(mu + e, dtype=jnp.float64)), dtype=np.float64)
        gm = np.asarray(target.grad_log_prob(jnp.asarray(mu - e, dtype=jnp.float64)), dtype=np.float64)
        hess[:, d] = -(gp - gm) / (2.0 * eps)

    hess = 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(hess)
    eigvals = np.maximum(eigvals, 1e-3)
    cov = (eigvecs / eigvals[None, :]) @ eigvecs.T

    var = np.maximum(np.diag(cov), 1e-6)
    std = np.sqrt(var)
    z05 = 1.6448536269514722
    return {
        "mean": mu,
        "var": var,
        "q05": mu - z05 * std,
        "q95": mu + z05 * std,
    }
