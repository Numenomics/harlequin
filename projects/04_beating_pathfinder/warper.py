"""Mutable solver for 04_beating_pathfinder: Fast Variational & Quasi-Newton Proposals."""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from shared.gates import CountedTarget


def fit_and_sample(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Single-path L-BFGS mode-finding + local diagonal Gaussian proposal."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 0.5, size=(dim,))

    def neg_val_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = counted_target.value_and_grad(jnp.asarray(x_np, dtype=jnp.float64))
        v = float(val)
        g = np.asarray(grad, dtype=np.float64)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e12, np.zeros_like(x_np)
        return -v, -g

    res = minimize(
        neg_val_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-4.0, 4.0)] * dim,
        options={"maxiter": 30, "ftol": 1e-4},
    )
    loc = np.asarray(res.x, dtype=np.float64)

    # Estimate diagonal scale via central curvature probe around the mode
    eps = 1e-3
    scales = np.ones(dim, dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = counted_target.value_and_grad(jnp.asarray(loc + e, dtype=jnp.float64))
        _, gm = counted_target.value_and_grad(jnp.asarray(loc - e, dtype=jnp.float64))
        curv = -float(gp[d] - gm[d]) / (2.0 * eps)
        scales[d] = 1.0 / np.sqrt(np.clip(curv, 1e-2, 1e4))
    scales = np.clip(scales, 0.3, 5.0)

    def log_q_fn(thetas: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
        z = (arr - loc[None, :]) / scales[None, :]
        lp = -0.5 * np.sum(z**2, axis=-1) - np.sum(np.log(scales * np.sqrt(2.0 * np.pi)))
        return lp

    samples = loc[None, :] + rng.normal(size=(n_samples, dim)) * scales[None, :]
    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
