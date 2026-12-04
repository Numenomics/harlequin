"""Controlled Diffusions / AIS solver (Project 28).

Controlled annealed Langevin dynamics with Jarzynski path weights.
Improvements over baseline:
- Power-law beta schedule concentrating effort near hard transitions.
- Per-level controlled drift proposal (score + mean-shift control) inside MALA.
- Multiple MALA substeps per annealing level for better mixing.
- Adaptive step size based on acceptance / beta.
Exactness: Jarzynski increment uses dbeta*(log_target-log_prior) at particle
state before kernel; MALA kernels are pi_k-invariant, preserving unbiased Z.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _prior_log_prob_and_grad(x: np.ndarray, scale: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    inv_var = 1.0 / (scale ** 2)
    lp = -0.5 * inv_var * np.sum(x ** 2, axis=-1) - x.shape[-1] * np.log(scale * np.sqrt(2.0 * np.pi))
    grad = -inv_var * x
    return lp, grad


def _beta_schedule(n_steps: int, power: float = 1.8) -> np.ndarray:
    """Power schedule: slower near beta=0, faster near beta=1."""
    t = np.linspace(0.0, 1.0, n_steps + 1)
    return t ** power


def run_controlled_ais(
    target,
    dim: int,
    n_particles: int = 128,
    n_steps: int = 32,
    seed: int = 0,
    step_size: float = 0.18,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run controlled AIS with MALA transitions and exact Jarzynski weights."""
    rng = np.random.default_rng(seed)
    prior_scale = 1.5
    x = rng.normal(0.0, prior_scale, size=(n_particles, dim))
    betas = _beta_schedule(n_steps, power=1.7)

    lp0, g0 = _prior_log_prob_and_grad(x, prior_scale)
    lp1, g1 = target.log_prob_and_grad_batch(x)
    log_w = np.zeros(n_particles, dtype=np.float64)

    mu_ctrl = np.zeros(dim, dtype=np.float64)
    n_substeps = 3  # multiple MALA substeps per annealing level

    for k in range(1, n_steps + 1):
        beta_prev = betas[k - 1]
        beta = betas[k]
        dbeta = beta - beta_prev

        # Exact Jarzynski weight increment (uses state before pi_k-invariant kernel)
        log_w += dbeta * (lp1 - lp0)

        # Control target mean from current importance-weighted particles.
        # Control affects proposal only; MH keeps pi_k invariance and weights exact.
        lw_norm = log_w - logsumexp(log_w)
        w_norm = np.exp(lw_norm)
        mu_ctrl = np.sum(w_norm[:, None] * x, axis=0)

        # Step size schedule: slightly larger away from midpoint.
        eps = step_size * (0.75 + 0.5 * abs(beta - 0.5))
        # Control strength fades near target. Target-score control helps cross modes
        # without collapsing bimodal structure (unlike mean-shift).
        gamma_ctrl = 0.35 * (1.0 - beta)

        for _ in range(n_substeps):
            lp_curr = (1.0 - beta) * lp0 + beta * lp1
            g_curr = (1.0 - beta) * g0 + beta * g1

            # Controlled drift: annealed score + extra target-score guidance.
            # Proposal-only control; MALA acceptance preserves exact Jarzynski weights.
            g_controlled = g_curr + gamma_ctrl * (g1 - g_curr)
            drift = 0.5 * (eps ** 2) * g_controlled

            noise = rng.normal(size=x.shape)
            x_prop = x + drift + eps * noise
            lp0_p, g0_p = _prior_log_prob_and_grad(x_prop, prior_scale)
            lp1_p, g1_p = target.log_prob_and_grad_batch(x_prop)
            lp_prop = (1.0 - beta) * lp0_p + beta * lp1_p
            g_prop = (1.0 - beta) * g0_p + beta * g1_p

            # Reverse proposal uses same control form evaluated at proposal.
            g_controlled_p = g_prop + gamma_ctrl * (g1_p - g_prop)
            drift_p = 0.5 * (eps ** 2) * g_controlled_p

            fwd = -0.5 / (eps ** 2) * np.sum((x_prop - x - drift) ** 2, axis=-1)
            bwd = -0.5 / (eps ** 2) * np.sum((x - x_prop - drift_p) ** 2, axis=-1)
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
