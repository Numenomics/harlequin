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


def run_annealing(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_particles: int = 256,
    prior_scale: float = 2.0,
    target_ess_ratio: float = 0.85,
    max_stages: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Standard geometric annealing SMC (pi_t = pi_0^{1-t} pi_1^t) with ESS spacing."""
    rng = np.random.default_rng(seed)
    lp_vmap = jax.jit(jax.vmap(metered_target.log_prob))

    def log_pi0(x: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum((x / prior_scale) ** 2, axis=-1) - dim * np.log(
            prior_scale * np.sqrt(2.0 * np.pi)
        )

    particles = rng.normal(0.0, prior_scale, size=(n_particles, dim))
    lp0 = log_pi0(particles)
    lp1 = np.asarray(lp_vmap(jnp.asarray(particles, dtype=jnp.float64)), dtype=np.float64)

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
            # Binary search for next temperature achieving target ESS
            lo, hi = t, 1.0
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                inc = (mid - t) * delta_lp
                lw_cand = log_w + inc
                lw_norm = lw_cand - logsumexp(lw_cand)
                ess_cand = 1.0 / np.sum(np.exp(2.0 * lw_norm))
                if ess_cand >= target_ess_ratio * n_particles:
                    lo = mid
                else:
                    hi = mid
            t_next = 1.0 if (1.0 - lo) < 1e-3 else max(lo, t + 1.0 / max_stages)
            t_next = min(t_next, 1.0)

        inc = (t_next - t) * delta_lp
        log_w = log_w + inc
        # Incremental normalizing constant update
        log_z_hat += float(logsumexp(log_w) - np.log(n_particles))
        t = t_next

        # Systematic resampling + reset weights
        w_norm = np.exp(log_w - logsumexp(log_w))
        idx = _systematic_resample(w_norm, rng)
        particles = particles[idx]
        lp0 = lp0[idx]
        lp1 = lp1[idx]
        log_w = np.zeros(n_particles, dtype=np.float64)

        # Rejuvenate with 4 vectorized RWM steps at tempered target pi_t
        step_scale = 0.4 * (1.0 - 0.4 * t)
        lp_t = (1.0 - t) * lp0 + t * lp1
        for _ in range(4):
            prop = particles + step_scale * rng.normal(size=particles.shape)
            lp0_p = log_pi0(prop)
            lp1_p = np.asarray(lp_vmap(jnp.asarray(prop, dtype=jnp.float64)), dtype=np.float64)
            lp_t_p = (1.0 - t) * lp0_p + t * lp1_p
            acc = np.log(rng.uniform(size=n_particles)) < (lp_t_p - lp_t)
            particles[acc] = prop[acc]
            lp0[acc] = lp0_p[acc]
            lp1[acc] = lp1_p[acc]
            lp_t[acc] = lp_t_p[acc]

    return particles, log_w, float(log_z_hat)
