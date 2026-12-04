"""[MUTABLE] Baseline Gaussian AIS / Controlled Diffusion for 98_levy_bridge.

Anneals from a Gaussian reference N(0, 2^2 I) to the heavy-tailed target
using geometric AIS with systematic resampling and MALA rejuvenation.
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


def _log_prior(x: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    dim = x.shape[1]
    lp = -0.5 * np.sum((x / scale) ** 2, axis=-1) - 0.5 * dim * np.log(2.0 * np.pi * (scale**2))
    grad = -x / (scale**2)
    return lp, grad


def run_levy_bridge(
    target,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Run Gaussian AIS baseline on heavy-tailed target."""
    rng = np.random.default_rng(seed)
    scale0 = 2.5
    betas = np.linspace(0.0, 1.0, 16) ** 2
    betas[-1] = 1.0

    particles = rng.normal(0.0, scale0, size=(n_particles, dim))
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z = 0.0
    step_size = 0.5 / np.sqrt(max(dim, 1))

    lp_t = target.log_prob_batch(particles)
    lp_0, _ = _log_prior(particles, scale0)

    for t in range(1, len(betas)):
        db = float(betas[t] - betas[t - 1])
        inc = db * (lp_t - lp_0)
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

        # Vectorized RWMH rejuvenation at beta[t]
        b = float(betas[t])
        lp_0, _ = _log_prior(particles, scale0)
        lp_t = target.log_prob_batch(particles)
        lp_cur = (1.0 - b) * lp_0 + b * lp_t
        for _ in range(4):
            prop = particles + step_size * rng.normal(size=(n_particles, dim))
            lp_0_p, _ = _log_prior(prop, scale0)
            lp_t_p = target.log_prob_batch(prop)
            lp_prop = (1.0 - b) * lp_0_p + b * lp_t_p
            acc = np.log(rng.uniform(size=n_particles)) < (lp_prop - lp_cur)
            particles[acc] = prop[acc]
            lp_cur[acc] = lp_prop[acc]
            lp_t[acc] = lp_t_p[acc]

    return {
        "particles": particles,
        "log_weights": log_w,
        "log_Z": log_z,
    }
