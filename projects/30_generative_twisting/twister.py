"""Baseline Generative Twisting / DPS-SMC solver (Project 30).

Literature baseline: Basic Diffusion Posterior Sampling (DPS) wrapped in
32-particle SMC conditioned on an analytical Gaussian-mixture pretrained prior.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def run_twisted_smc(
    target,
    dim: int,
    n_particles: int = 32,
    n_steps: int = 30,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 32-particle DPS-SMC from t=1 (prior noise) to t=0 (posterior)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_particles, dim))
    log_w = np.zeros(n_particles, dtype=np.float64)

    ts = np.linspace(1.0, 0.02, n_steps)
    dt = ts[0] - ts[1]
    beta = 3.0  # VP-SDE constant rate

    prev_ll = np.zeros(n_particles, dtype=np.float64)
    for step_idx, t in enumerate(ts):
        alpha_t = float(np.exp(-0.5 * beta * t))
        sigma_t = float(np.sqrt(max(1.0 - alpha_t ** 2, 1e-6)))

        score_prior, x0_hat = target.prior_score_and_tweedie(x, alpha_t, sigma_t)
        ll_hat, grad_ll = target.log_likelihood_and_grad(x0_hat)

        # Annealed twisting increment
        lam = 1.0 - t
        log_w += (lam * ll_hat - prev_ll)
        prev_ll = lam * ll_hat

        # Systematic resampling when ESS drops below N/2
        lw_norm = log_w - logsumexp(log_w)
        ess = 1.0 / float(np.sum(np.exp(2.0 * lw_norm)))
        if ess < 0.5 * n_particles and step_idx < n_steps - 1:
            probs = np.exp(lw_norm)
            u0 = rng.uniform() / n_particles
            u = u0 + np.arange(n_particles) / n_particles
            idx = np.searchsorted(np.cumsum(probs), u)
            idx = np.clip(idx, 0, n_particles - 1)
            x = x[idx]
            prev_ll = prev_ll[idx]
            score_prior = score_prior[idx]
            grad_ll = grad_ll[idx]
            log_w = np.zeros(n_particles, dtype=np.float64)

        # Reverse VP-SDE Euler-Maruyama step with DPS guidance
        dps_scale = 0.25 * alpha_t
        total_score = score_prior + dps_scale * grad_ll
        drift = -0.5 * beta * x - beta * total_score
        noise = rng.normal(size=x.shape) if step_idx < n_steps - 1 else 0.0
        x = x - drift * dt + np.sqrt(beta * dt) * noise

    # Final exact posterior likelihood correction wrt Tweedie estimate
    ll_final = target.log_likelihood(x)
    log_w += ll_final - prev_ll
    log_weights = log_w - logsumexp(log_w)
    return x, log_weights
