"""[MUTABLE] Baseline single-level Laplace/diagonal-Gaussian importance sampler.

Replace this with Renormalization-Group (RG) Posterior Flows: iteratively
cluster strongly coupled variables, coarse-grain into effective block-spin
super-variables until the top level is trivial, sample exact i.i.d., and invert
the RG hierarchy with exact normalized ``log_q(theta)``.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def rg_importance_sample(
    target: CountedTarget,
    dim: int,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit a single-level diagonal-Gaussian Laplace proposal and draw IS samples.

    Returns ``(samples, log_q, log_q_fn)`` where ``log_q_fn(x)`` evaluates the
    exact normalized proposal log-density on ``(N, dim)`` arrays.
    """
    rng = np.random.default_rng(seed)
    theta = np.zeros(dim, dtype=np.float64)

    lr = 0.05
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    n_steps = 40

    for t in range(1, n_steps + 1):
        _, g_arr = target.value_and_grad(jnp.asarray(theta, dtype=jnp.float64))
        g = np.asarray(g_arr, dtype=np.float64)
        if not np.all(np.isfinite(g)):
            break
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g**2)
        m_hat = m / (1.0 - 0.9**t)
        v_hat = v / (1.0 - 0.999**t)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-6)

    n_probes = 8
    diag_hess = np.zeros(dim, dtype=np.float64)
    eps = 1e-2
    for _ in range(n_probes):
        r = rng.choice([-1.0, 1.0], size=dim)
        _, gp = target.value_and_grad(jnp.asarray(theta + eps * r, dtype=jnp.float64))
        _, gm = target.value_and_grad(jnp.asarray(theta - eps * r, dtype=jnp.float64))
        hvp = (np.asarray(gp, dtype=np.float64) - np.asarray(gm, dtype=np.float64)) / (2.0 * eps)
        diag_hess += np.abs(r * hvp)
    diag_hess /= float(n_probes)

    stds = 1.25 / np.sqrt(np.clip(diag_hess, 1e-2, 1e4))
    stds = np.clip(stds, 0.05, 5.0)
    log_norm = -float(np.sum(np.log(stds))) - 0.5 * dim * np.log(2.0 * np.pi)

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        z_x = (np.asarray(x, dtype=np.float64) - theta[None, :]) / stds[None, :]
        return -0.5 * np.sum(z_x**2, axis=1) + log_norm

    z = rng.standard_normal((n_samples, dim))
    samples = theta[None, :] + z * stds[None, :]
    log_q = log_q_fn(samples)
    return samples, log_q, log_q_fn
