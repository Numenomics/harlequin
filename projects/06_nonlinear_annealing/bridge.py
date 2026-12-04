"""Mutable solver for 06_nonlinear_annealing: Nonlinear Annealing & SMC Bridges."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from shared.gates import MeteredTarget


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.uniform() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def _log_prior(x: np.ndarray, prior_scale: float) -> np.ndarray:
    dim = x.shape[-1]
    return -0.5 * np.sum((x / prior_scale) ** 2, axis=-1) - dim * np.log(prior_scale * np.sqrt(2.0 * np.pi))


def run_annealing(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_particles: int = 256,
    prior_scale: float = 2.0,
    target_ess_ratio: float = 0.9,
    max_stages: int = 36,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Geometric annealing SMC with adaptive ESS spacing and covariance-adaptive RWM rejuvenation.

    The temperature schedule is adaptively chosen by ESS (nonlinear in practice), and rejuvenation
    uses a moment-matched Gaussian proposal to preserve diversity.
    """
    rng = np.random.default_rng(seed)
    lp_vmap = jax.jit(jax.vmap(metered_target.log_prob))

    particles = rng.normal(0.0, prior_scale, size=(n_particles, dim))
    lp0 = _log_prior(particles, prior_scale)
    lp1 = np.array(lp_vmap(jnp.asarray(particles, dtype=jnp.float64)), dtype=np.float64, copy=True)

    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z_hat = 0.0
    t = 0.0
    stage = 0

    while t < 1.0 and stage < max_stages:
        stage += 1
        delta_lp = lp1 - lp0
        if stage == max_stages:
            t_next = 1.0
        else:
            lo, hi = t, 1.0
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                inc = (mid - t) * delta_lp
                lw_cand = log_w + inc
                lw_norm = lw_cand - logsumexp(lw_cand)
                ess_cand = 1.0 / np.sum(np.exp(2.0 * lw_norm))
                if ess_cand >= target_ess_ratio * n_particles:
                    lo = mid
                else:
                    hi = mid
            min_step = (1.0 - t) / max(1, (max_stages - stage + 1))
            t_next = 1.0 if (1.0 - lo) < 1e-3 else max(lo, t + 0.2 * min_step)
            t_next = min(t_next, 1.0)

        inc = (t_next - t) * delta_lp
        log_w = log_w + inc
        log_z_hat += float(logsumexp(log_w) - np.log(n_particles))
        t = t_next

        w_norm = np.exp(log_w - logsumexp(log_w))
        idx = _systematic_resample(w_norm, rng)
        particles = particles[idx]
        lp0 = lp0[idx]
        lp1 = lp1[idx]
        log_w = np.zeros(n_particles, dtype=np.float64)

        # Covariance-adaptive RWM rejuvenation at tempered target pi_t
        lp_t = (1.0 - t) * lp0 + t * lp1
        cov = np.cov(particles.T)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov = cov + 1e-6 * np.eye(dim)
        scale = 0.6 / np.sqrt(dim)
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            chol = np.eye(dim) * (np.std(particles) + 1e-6)

        n_steps = 6
        for _ in range(n_steps):
            noise = rng.normal(size=particles.shape)
            prop = particles + scale * (noise @ chol.T)
            lp0_p = _log_prior(prop, prior_scale)
            lp1_p = np.array(lp_vmap(jnp.asarray(prop, dtype=jnp.float64)), dtype=np.float64, copy=True)
            lp_t_p = (1.0 - t) * lp0_p + t * lp1_p
            acc = np.log(rng.uniform(size=n_particles)) < (lp_t_p - lp_t)
            particles[acc] = prop[acc]
            lp0[acc] = lp0_p[acc]
            lp1[acc] = lp1_p[acc]
            lp_t[acc] = lp_t_p[acc]
            acc_rate = float(np.mean(acc))
            if acc_rate > 0.35:
                scale = min(scale * 1.08, 1.5)
            elif acc_rate < 0.15:
                scale = max(scale * 0.92, 1e-4)

    return particles, log_w, float(log_z_hat)
