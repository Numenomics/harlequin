"""Exact Tier-2 Streaming Assimilation SMC / IBIS solver (Project 45).

Implements Chopin (2002) Iterated Batch Importance Sampling (IBIS) over T
incoming data batches D_1, ..., D_T using only the metered oracle
(``target.log_prior`` and ``target.log_likelihood_batch``):

1. Initialization:
   Draw N particles from a base proposal q_0 = N(0, I), evaluate the actual
   prior via ``target.log_prior(particles)``, and set exact initial importance
   weights log_w = log_prior - log_q0 (exact for any prior, not only N(0, I)).

2. Incremental batch assimilation (t = 0, ..., T - 1):
   Evaluate ``ll_t = target.log_likelihood_batch(t, particles)``, update
   ``log_w += ll_t``, accumulate the exact SMC marginal-likelihood increment
   ``log_z += logsumexp(log_w) - logsumexp(prev_log_w)``, and cache
   ``log_pi += ll_t`` so each particle tracks its exact log posterior up to t.

3. ESS-triggered systematic resampling and exact pi_t-invariant rejuvenation:
   Only when ESS < ESS_FRACTION * N (and t < T - 1), fit a covariance-adapted
   Gaussian proposal q_t from the weighted particle moments, perform systematic
   resampling (resetting log_w to uniform), and apply an exact Metropolis-Hastings
   independence kernel targeting pi_t(theta) = p_0(theta) prod_{s=0}^t L_s(theta)
   using metered ``target.log_prior`` and ``target.log_likelihood_batch`` calls.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

ESS_FRACTION = 0.15
PROPOSAL_INFLATE = 1.15
RIDGE = 1e-6


def _systematic_resample(weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    positions = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(weights), positions), n - 1)


def _log_mvnorm(x: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Exact log-density of N(mean, chol @ chol.T) for batch x of shape (N, D)."""
    d = x.shape[1]
    diff = (x - mean[None, :]).T  # (D, N)
    sol = np.linalg.solve(chol, diff)
    quad = np.sum(sol * sol, axis=0)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return -0.5 * (quad + logdet + d * np.log(2.0 * np.pi))


def _weighted_moments(particles: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted mean and regularized covariance of the particle cloud."""
    d = particles.shape[1]
    mean = weights @ particles
    diff = particles - mean[None, :]
    cov = (diff.T * weights[None, :]) @ diff
    cov = 0.5 * (cov + cov.T) + RIDGE * np.eye(d)
    return mean, cov


def _log_posterior_up_to(target, t: int, theta: np.ndarray) -> np.ndarray:
    """Exact metered log unnormalized posterior log p_0(theta) + sum_{s=0}^t log L_s(theta)."""
    lp = target.log_prior(theta).copy()
    for s in range(t + 1):
        lp = lp + target.log_likelihood_batch(s, theta)
    return lp


def run_streaming_smc(
    target,
    n_particles: int = 512,
    seed: int = 0,
    ess_fraction: float = ESS_FRACTION,
    proposal_inflate: float = PROPOSAL_INFLATE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run exact Tier-2 Streaming SMC (IBIS) returning (particles, log_weights, log_z_hat)."""
    rng = np.random.default_rng(seed)
    n, d = int(n_particles), int(target.dim)

    # Initial importance cloud from q_0 = N(0, I) with exact prior weighting
    particles = rng.standard_normal((n, d))
    log_q0 = -0.5 * np.sum(particles * particles, axis=-1) - 0.5 * d * np.log(2.0 * np.pi)
    log_pi = np.asarray(target.log_prior(particles), dtype=np.float64)
    log_w = log_pi - log_q0
    log_z = float(logsumexp(log_w) - np.log(n))
    # Normalize log_w to sum to 1 in probability space for clean incremental updates
    log_w = log_w - logsumexp(log_w)

    for t in range(int(target.n_batches)):
        ll = np.asarray(target.log_likelihood_batch(t, particles), dtype=np.float64)
        prev_lse = float(logsumexp(log_w))
        log_w = log_w + ll
        log_pi = log_pi + ll
        new_lse = float(logsumexp(log_w))
        log_z += new_lse - prev_lse

        log_w_norm = log_w - new_lse
        w = np.exp(log_w_norm)
        ess = 1.0 / float(np.sum(w * w))

        if ess < ess_fraction * n and t < int(target.n_batches) - 1:
            mean_t, cov_t = _weighted_moments(particles, w)
            chol_t = np.linalg.cholesky(proposal_inflate * cov_t)

            # Systematic resampling resets weights to uniform
            idx = _systematic_resample(w, n, rng)
            particles = particles[idx].copy()
            log_pi = log_pi[idx].copy()
            log_w = np.full(n, -np.log(n), dtype=np.float64)

            # Exact pi_t-invariant independence MH rejuvenation kernel
            prop = mean_t[None, :] + rng.standard_normal((n, d)) @ chol_t.T
            log_pi_prop = _log_posterior_up_to(target, t, prop)
            log_q_cur = _log_mvnorm(particles, mean_t, chol_t)
            log_q_prop = _log_mvnorm(prop, mean_t, chol_t)

            log_alpha = (log_pi_prop + log_q_cur) - (log_pi + log_q_prop)
            accept = np.isfinite(log_alpha) & (np.log(rng.random(n)) < log_alpha)
            particles[accept] = prop[accept]
            log_pi[accept] = log_pi_prop[accept]

    log_w = log_w - logsumexp(log_w)
    return particles, log_w, float(log_z)
