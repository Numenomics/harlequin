"""Streaming Assimilation SMC solver (Project 45).

Iteration 2: zero-restart incremental SMC with ESS-gated systematic resampling
and covariance-adapted independence-MH rejuvenation concentrated on the two
batches where the particle cloud degenerates.  The Gaussian prior is evaluated
analytically (sampling from a known prior needs no oracle call), and the
rejuvenation proposal is an inflated Gaussian fitted to the *pre-resampling*
weighted cloud.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

ESS_FRACTION = 0.5
REJUV_BATCHES = (0, 1)
PROPOSAL_INFLATION = 2.0
RIDGE = 1e-6


def _systematic_resample(weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    positions = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(weights), positions), n - 1)


def _log_prior(theta: np.ndarray) -> np.ndarray:
    """Analytic log density of the standard-normal prior (constant omitted)."""
    return -0.5 * np.sum(theta ** 2, axis=1)


def _log_gaussian(theta: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> np.ndarray:
    d = theta.shape[1]
    z = np.linalg.solve(chol, (theta - mean).T).T
    return -0.5 * np.sum(z ** 2, axis=1) - np.sum(np.log(np.diag(chol)))


def run_streaming_smc(
    target,
    n_particles: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n, d = n_particles, target.dim

    particles = rng.standard_normal((n, d))
    log_post = _log_prior(particles)
    log_w = np.zeros(n)
    log_z = 0.0

    for t in range(target.n_batches):
        ll = target.log_likelihood_batch(t, particles)
        log_post += ll
        log_w += ll
        m = logsumexp(log_w)
        log_z += m - np.log(n)
        w = np.exp(log_w - m)
        ess = 1.0 / np.sum(w ** 2)

        if ess < ESS_FRACTION * n and t < target.n_batches - 1:
            # Covariance-adapted proposal from the informative pre-resample cloud.
            mu = w @ particles
            x = particles - mu
            cov = (x * w[:, None]).T @ x / max(1.0 - np.sum(w ** 2), 1e-8) + RIDGE * np.eye(d)
            chol = np.linalg.cholesky(cov * PROPOSAL_INFLATION)

            idx = _systematic_resample(w, n, rng)
            particles, log_post = particles[idx], log_post[idx]
            log_w = np.zeros(n)
            log_q = _log_gaussian(particles, mu, chol)

            if t in REJUV_BATCHES:
                proposal = mu + rng.standard_normal((n, d)) @ chol.T
                lp_prop = _log_prior(proposal)
                for k in range(t + 1):
                    lp_prop += target.log_likelihood_batch(k, proposal)
                log_q_prop = _log_gaussian(proposal, mu, chol)
                accept = np.log(rng.random(n)) < (lp_prop - log_post) - (log_q_prop - log_q)
                particles[accept], log_post[accept] = proposal[accept], lp_prop[accept]

    log_w_norm = log_w - logsumexp(log_w)
    return particles, log_w_norm, log_z
