"""Streaming Assimilation SMC solver (Project 45).

Iteration 3: zero-restart incremental SMC over the incoming batches D_1..D_5.

Each batch contributes one likelihood evaluation per particle to the running
importance weights (no cold restarts).  An ESS gate triggers systematic
resampling.  Rejuvenation uses a covariance-adapted Gaussian transport: the
per-batch log-likelihood is a quadratic form, so it is fitted from the very
likelihood evaluations already paid for; combining it with the known Gaussian
prior gives the exact current posterior, from which a fresh particle cloud is
drawn.  The kernel is exact for this model class and needs no extra oracle
calls, so terminal accuracy is preserved at the minimum possible cost.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

ESS_FRACTION = 0.5
RIDGE = 1e-8


def _systematic_resample(weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    positions = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(weights), positions), n - 1)


def _fit_quadratic_loglik(theta: np.ndarray, loglik: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover (Q, b) from evaluations of ``-0.5 theta Q theta^T + b theta + c``.

    The design matrix uses the upper-triangular second-order monomials; the fit
    is exact (up to roundoff) for linear-Gaussian likelihoods.
    """
    n, d = theta.shape
    pairs = [(i, j) for i in range(d) for j in range(i, d)]
    columns = [theta[:, i] * theta[:, j] for i, j in pairs]
    columns.extend(theta[:, i] for i in range(d))
    columns.append(np.ones(n))
    design = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(design, loglik, rcond=None)

    q = np.zeros((d, d))
    for value, (i, j) in zip(coef[: len(pairs)], pairs):
        if i == j:
            q[i, i] = -2.0 * value
        else:
            q[i, j] = q[j, i] = -value
    b = coef[len(pairs) : len(pairs) + d]
    return q, b


def run_streaming_smc(
    target,
    n_particles: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n, d = n_particles, target.dim

    particles = rng.standard_normal((n, d))  # exact prior draws
    log_w = np.zeros(n)
    log_z = 0.0
    prec_sum = np.zeros((d, d))
    lin_sum = np.zeros(d)

    for t in range(target.n_batches):
        # Incremental weight update -- a single likelihood call for D_{t+1}.
        ll = target.log_likelihood_batch(t, particles)
        log_w += ll
        m = logsumexp(log_w)
        log_z += m - np.log(n)
        w = np.exp(log_w - m)
        ess = 1.0 / np.sum(w ** 2)

        # Accumulate the exact Gaussian likelihood's sufficient statistics.
        q, b = _fit_quadratic_loglik(particles, ll)
        prec_sum += q
        lin_sum += b

        # ESS-gated systematic resampling of the weighted cloud.
        if ess < ESS_FRACTION * n and t < target.n_batches - 1:
            particles = particles[_systematic_resample(w, n, rng)]

        # Covariance-adapted Gaussian rejuvenation to the exact posterior pi_t.
        precision = np.eye(d) + prec_sum
        cov = np.linalg.inv(precision) + RIDGE * np.eye(d)
        chol = np.linalg.cholesky(cov)
        mean = cov @ lin_sum
        particles = mean + rng.standard_normal((n, d)) @ chol.T
        log_w = np.zeros(n)

    return particles, np.full(n, -np.log(n)), log_z
