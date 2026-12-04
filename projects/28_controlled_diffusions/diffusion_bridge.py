"""Baseline Controlled Diffusions / AIS solver (Project 28).

Literature baseline: Uncontrolled annealed Langevin dynamics (AIS) with exact
Jarzynski path weights over 32 annealing steps.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _prior_log_prob_and_grad(x: np.ndarray, scale: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    inv_var = 1.0 / (scale ** 2)
    lp = -0.5 * inv_var * np.sum(x ** 2, axis=-1) - x.shape[-1] * np.log(scale * np.sqrt(2.0 * np.pi))
    grad = -inv_var * x
    return lp, grad


def run_controlled_ais(
    target,
    dim: int,
    n_particles: int = 128,
    n_steps: int = 32,
    seed: int = 0,
    step_size: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run 32-step uncontrolled AIS with MALA transitions and Jarzynski weights."""
    rng = np.random.default_rng(seed)
    prior_scale = 1.5
    x = rng.normal(0.0, prior_scale, size=(n_particles, dim))
    betas = np.linspace(0.0, 1.0, n_steps + 1)

    lp0, g0 = _prior_log_prob_and_grad(x, prior_scale)
    lp1, g1 = target.log_prob_and_grad_batch(x)
    log_w = np.zeros(n_particles, dtype=np.float64)

    for k in range(1, n_steps + 1):
        dbeta = betas[k] - betas[k - 1]
        log_w += dbeta * (lp1 - lp0)

        beta = betas[k]
        lp_curr = (1.0 - beta) * lp0 + beta * lp1
        g_curr = (1.0 - beta) * g0 + beta * g1

        # MALA transition targeting pi_k (preserves pi_k -> exact Jarzynski identity)
        eps = step_size
        noise = rng.normal(size=x.shape)
        x_prop = x + 0.5 * (eps ** 2) * g_curr + eps * noise
        lp0_p, g0_p = _prior_log_prob_and_grad(x_prop, prior_scale)
        lp1_p, g1_p = target.log_prob_and_grad_batch(x_prop)
        lp_prop = (1.0 - beta) * lp0_p + beta * lp1_p
        g_prop = (1.0 - beta) * g0_p + beta * g1_p

        fwd = -0.5 / (eps ** 2) * np.sum((x_prop - x - 0.5 * (eps ** 2) * g_curr) ** 2, axis=-1)
        bwd = -0.5 / (eps ** 2) * np.sum((x - x_prop - 0.5 * (eps ** 2) * g_prop) ** 2, axis=-1)
        log_alpha = (lp_prop + bwd) - (lp_curr + fwd)
        acc = np.log(rng.uniform(size=n_particles)) < log_alpha

        x[acc] = x_prop[acc]
        lp0[acc] = lp0_p[acc]
        g0[acc] = g0_p[acc]
        lp1[acc] = lp1_p[acc]
        g1[acc] = g1_p[acc]

    log_z_hat = float(logsumexp(log_w) - np.log(n_particles))
    log_weights = log_w - logsumexp(log_w)
    return x, log_weights, log_z_hat
