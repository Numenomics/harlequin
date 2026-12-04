"""Baseline Optimal-Transport Ensemble Fusion solver (Project 48).

Literature baseline: Simple equal-weight mixture of the 3 heterogeneous
imperfect ensembles polished by exact Importance Sampling.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _fit_gaussian_log_q(particles: np.ndarray, query: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    """Evaluate log N(query; mu, cov) fitted to particles."""
    mu = np.mean(particles, axis=0)
    cov = np.cov(particles, rowvar=False) + reg * np.eye(particles.shape[1])
    prec = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(cov)
    diff = query - mu[None, :]
    quad = np.sum((diff @ prec) * diff, axis=-1)
    return -0.5 * (quad + particles.shape[1] * np.log(2.0 * np.pi) + logdet)


def fuse_ensembles(
    target,
    ensembles: list[np.ndarray],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fuse 3 heterogeneous ensembles via equal-weight mixture + exact IS."""
    del seed
    particles = np.vstack(ensembles)
    k = len(ensembles)

    # Equal-weight mixture proposal density log q_mix(x)
    comp_lqs = np.stack([_fit_gaussian_log_q(ens, particles) for ens in ensembles], axis=0)
    log_q_mix = logsumexp(comp_lqs - np.log(k), axis=0)

    log_p = target.log_prob_batch(particles)
    log_w = log_p - log_q_mix
    log_z_hat = float(logsumexp(log_w) - np.log(particles.shape[0]))
    log_w_norm = log_w - logsumexp(log_w)
    return particles, log_w_norm, log_z_hat
