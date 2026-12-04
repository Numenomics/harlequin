"""Streaming Assimilation SMC solver (Project 45).

Iteration 1: zero-restart incremental SMC.  Particles are drawn once from the
prior, reweighted by each incoming batch, systematically resampled when the
ESS drops below half the population, and rejuvenated with a covariance-adapted
random-walk Metropolis kernel targeting the current posterior.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

ESS_FRACTION = 0.5
RWM_SCALE = 2.38
RIDGE = 1e-6


def _systematic_resample(weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling: one uniform offset, equally spaced anchors."""
    positions = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(weights), positions), n - 1)


def _log_target(target, theta: np.ndarray, t: int) -> np.ndarray:
    """Log posterior of the data seen up to batch ``t`` (prior + batches 0..t)."""
    lp = target.log_prior(theta)
    for k in range(t + 1):
        lp += target.log_likelihood_batch(k, theta)
    return lp


def run_streaming_smc(
    target,
    n_particles: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Incrementally assimilate batches D_1..D_5 with ESS-gated resample-move SMC."""
    rng = np.random.default_rng(seed)
    n, d = n_particles, target.dim

    particles = rng.standard_normal((n, d))
    log_post = target.log_prior(particles)
    log_w = np.zeros(n)
    log_z = 0.0

    for t in range(target.n_batches):
        # Incremental importance update -- one likelihood evaluation per batch.
        ll = target.log_likelihood_batch(t, particles)
        log_post += ll
        log_w += ll
        m = logsumexp(log_w)
        log_z += m - np.log(n)
        w = np.exp(log_w - m)

        if 1.0 / np.sum(w ** 2) < ESS_FRACTION * n and t < target.n_batches - 1:
            idx = _systematic_resample(w, n, rng)
            particles, log_post = particles[idx], log_post[idx]
            log_w = np.zeros(n)

            # Covariance-adapted RWM rejuvenation of the duplicated particles.
            cov = np.cov(particles.T) + RIDGE * np.eye(d)
            chol = np.linalg.cholesky(cov)
            scale = RWM_SCALE / np.sqrt(d)
            proposals = particles + (rng.standard_normal((n, d)) @ chol.T) * scale
            lp_prop = _log_target(target, proposals, t)
            accept = np.log(rng.random(n)) < (lp_prop - log_post)
            particles[accept], log_post[accept] = proposals[accept], lp_prop[accept]

    log_w_norm = log_w - logsumexp(log_w)
    return particles, log_w_norm, log_z
