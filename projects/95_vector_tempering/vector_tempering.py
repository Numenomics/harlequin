"""[MUTABLE] Baseline scalar geometric SMC tempering for 95_vector_tempering.

Anneals a scalar temperature beta in [0, 1] along a fixed geometric schedule
with systematic resampling and MALA rejuvenation steps.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.uniform() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def run_vector_tempering(
    target,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Run scalar geometric SMC tempering from beta=0 to beta=1."""
    rng = np.random.default_rng(seed)
    betas = np.linspace(0.0, 1.0, 16) ** 2
    betas[-1] = 1.0

    particles = target.sample_prior(n_particles, rng)
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z = 0.0
    step_size = 0.25 / np.sqrt(max(dim, 1))

    for t in range(1, len(betas)):
        db = float(betas[t] - betas[t - 1])
        ll_n = target.log_lik_per_datum_batch(particles)
        inc = db * np.sum(ll_n, axis=-1)
        log_w_unnorm = log_w + inc
        log_z += float(logsumexp(log_w_unnorm) - logsumexp(log_w))
        w = np.exp(log_w_unnorm - logsumexp(log_w_unnorm))

        ess = 1.0 / float(np.sum(w**2))
        if ess < 0.65 * n_particles:
            idx = _systematic_resample(w, rng)
            particles = particles[idx].copy()
            log_w = np.zeros(n_particles, dtype=np.float64)
        else:
            log_w = np.log(np.maximum(w, 1e-300))

        # Vectorized MALA rejuvenation at beta[t]
        lp, grad = target.tempered_log_prob_and_grad(particles, float(betas[t]))
        for _ in range(3):
            noise = rng.normal(0.0, 1.0, size=(n_particles, dim))
            prop = particles + 0.5 * (step_size**2) * grad + step_size * noise
            lp_p, grad_p = target.tempered_log_prob_and_grad(prop, float(betas[t]))
            diff_f = prop - particles - 0.5 * (step_size**2) * grad
            diff_b = particles - prop - 0.5 * (step_size**2) * grad_p
            lq_f = -0.5 * np.sum(diff_f**2, axis=-1) / (step_size**2)
            lq_b = -0.5 * np.sum(diff_b**2, axis=-1) / (step_size**2)
            log_alpha = (lp_p + lq_b) - (lp + lq_f)
            acc = np.log(rng.uniform(size=n_particles)) < log_alpha
            particles[acc] = prop[acc]
            lp[acc] = lp_p[acc]
            grad[acc] = grad_p[acc]

    return {
        "particles": particles,
        "log_weights": log_w,
        "log_Z": log_z,
        "final_beta": float(betas[-1]),
    }
