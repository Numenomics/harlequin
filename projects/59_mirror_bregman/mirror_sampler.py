"""Literature baseline for Project 59: Mirror / Bregman MCMC.

Standard Euclidean HMC with log (positive orthant) and stick-breaking (simplex)
unconstrained parameterizations.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def _orthant_val_grad(target, u: np.ndarray) -> tuple[float, np.ndarray]:
    x = np.exp(np.clip(u, -20.0, 20.0))
    lp, gx = target.value_and_grad(x)
    log_jac = float(np.sum(np.clip(u, -20.0, 20.0)))
    grad_u = gx * x + 1.0
    return float(lp) + log_jac, grad_u


def _simplex_forward(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    d_m1 = u.shape[0]
    offsets = np.log(np.arange(d_m1, 0, -1, dtype=np.float64))
    z = np.clip(_sigmoid(u - offsets), 1e-12, 1.0 - 1e-12)
    x = np.empty(d_m1 + 1, dtype=np.float64)
    rem = 1.0
    for k in range(d_m1):
        x[k] = rem * z[k]
        rem *= 1.0 - z[k]
    x[d_m1] = rem
    powers = np.arange(d_m1, 0, -1, dtype=np.float64)
    log_jac = float(np.sum(np.log(z) + powers * np.log(1.0 - z)))
    return x, z, log_jac


def _simplex_val_grad(target, u: np.ndarray) -> tuple[float, np.ndarray]:
    x, z, log_jac = _simplex_forward(u)
    lp, gx = target.value_and_grad(x)
    d_m1 = u.shape[0]

    # Exact reverse-mode gradient through stick-breaking
    grad_u = np.empty(d_m1, dtype=np.float64)
    g_rem = float(gx[d_m1])
    rem = 1.0
    rems = np.empty(d_m1, dtype=np.float64)
    for k in range(d_m1):
        rems[k] = rem
        rem *= 1.0 - z[k]

    powers = np.arange(d_m1, 0, -1, dtype=np.float64)
    for k in range(d_m1 - 1, -1, -1):
        g_zk = float(gx[k]) * rems[k] - g_rem * rems[k]
        g_zk += (1.0 / z[k]) - powers[k] / (1.0 - z[k])
        grad_u[k] = g_zk * z[k] * (1.0 - z[k])
        g_rem = float(gx[k]) * z[k] + g_rem * (1.0 - z[k])

    return float(lp) + log_jac, grad_u


def _to_constrained(u: np.ndarray, domain_type: str) -> np.ndarray:
    if domain_type == "orthant":
        return np.exp(np.clip(u, -20.0, 20.0))
    x, _, _ = _simplex_forward(u)
    return x


def sample_mirror(target, seed: int = 0) -> np.ndarray:
    """Run 4-chain Euclidean HMC in unconstrained transform space."""
    dim = int(target.dim)
    domain_type = str(target.domain_type)
    u_dim = dim if domain_type == "orthant" else dim - 1
    val_grad_fn = _orthant_val_grad if domain_type == "orthant" else _simplex_val_grad

    n_chains = 4
    n_burn = 150
    n_samples = 400
    n_leapfrog = 6
    step_size = 0.22 if domain_type == "orthant" else 0.30

    rng = np.random.default_rng(seed)
    chains = np.empty((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        u = rng.normal(0.0, 0.3, size=u_dim)
        lp, grad = val_grad_fn(target, u)

        for it in range(n_burn + n_samples):
            p = rng.normal(0.0, 1.0, size=u_dim)
            h_cur = -lp + 0.5 * float(np.sum(p**2))

            u_new = u.copy()
            p_new = p + 0.5 * step_size * grad
            for step in range(n_leapfrog):
                u_new = u_new + step_size * p_new
                lp_new, grad_new = val_grad_fn(target, u_new)
                if step < n_leapfrog - 1:
                    p_new = p_new + step_size * grad_new
            p_new = p_new + 0.5 * step_size * grad_new
            h_new = -lp_new + 0.5 * float(np.sum(p_new**2))

            if np.isfinite(h_new) and np.log(rng.uniform()) < (h_cur - h_new):
                u, lp, grad = u_new, lp_new, grad_new

            if it >= n_burn:
                chains[c, it - n_burn] = _to_constrained(u, domain_type)

    return chains
