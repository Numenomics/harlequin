"""Mutable solver for 06_nonlinear_annealing: Nonlinear Annealing & Escorted SMC Bridges.

Implements a genuine nonlinear thermodynamic annealing bridge combining:
  1. Heavy-tailed Student-t reference pi_0 = t_df(0, prior_scale^2 I) with exact
     normalized density (Z_0 = 1).
  2. Nonlinear q-path (power-mean) annealing bridge (Masrani et al. 2021):
       log pi_beta(x) = (1 / (1 - q)) * log((1 - beta) * exp((1 - q) * log pi_0(x))
                                            + beta * exp((1 - q) * log p(x)))
     with q = 1.01, computed stably via logaddexp.
  3. Cross-fitted Escorted Jarzynski affine transport T_k between stages
     beta_{k-1} -> beta_k: particles are split into two disjoint halves A and B,
     each half's invertible diagonal affine map T_k is fitted from the opposite
     half's pilot weights, and the exact Jacobian log|det J_{T_k}| is added to
     the incremental Jarzynski log-weight to preserve unbiased Z estimation.
  4. Rejuvenation combining exact red-black Differential Evolution MCMC
     (alternating mode-hopping gamma = 1.0 and scaled DE moves) with
     covariance-preconditioned RWM.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from shared.gates import MeteredTarget

_Q_PATH = 1.01
_PRIOR_SCALE = 2.2
_PRIOR_DF = 8.0
_TRANSPORT_ETA = 0.30


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.uniform() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def _log_student_t(x: np.ndarray, scale: float, df: float) -> np.ndarray:
    dim = x.shape[-1]
    quad = np.sum((x / scale) ** 2, axis=-1)
    log_c = (
        gammaln(0.5 * (df + dim))
        - gammaln(0.5 * df)
        - 0.5 * dim * np.log(df * np.pi)
        - dim * np.log(scale)
    )
    return log_c - 0.5 * (df + dim) * np.log1p(quad / df)


def _sample_student_t(
    rng: np.random.Generator, n: int, dim: int, scale: float, df: float
) -> np.ndarray:
    z = rng.normal(0.0, scale, size=(n, dim))
    u = rng.chisquare(df, size=(n, 1))
    return z / np.sqrt(u / df)


def _log_q_path(lp0: np.ndarray, lp1: np.ndarray, beta: float, q: float = _Q_PATH) -> np.ndarray:
    """Nonlinear q-path (power-mean) intermediate log-density."""
    if beta <= 0.0:
        return lp0
    if beta >= 1.0:
        return lp1
    r = 1.0 - q
    return np.logaddexp(np.log(1.0 - beta) + r * lp0, np.log(beta) + r * lp1) / r


def _fit_diag_transport(
    x_fit: np.ndarray, w_fit: np.ndarray, eta: float = _TRANSPORT_ETA
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit damped invertible diagonal affine transport T(x) = mu_old + shift + (x - mu_old) * s."""
    mu_old = np.mean(x_fit, axis=0)
    mu_new = np.sum(w_fit[:, None] * x_fit, axis=0)
    var_old = np.var(x_fit, axis=0) + 1e-4
    var_new = np.sum(w_fit[:, None] * (x_fit - mu_new) ** 2, axis=0) + 1e-4
    scale_ratio = np.clip(np.sqrt(var_new / var_old), 0.7, 1.4) ** eta
    shift = eta * (mu_new - mu_old)
    logdet = float(np.sum(np.log(scale_ratio)))
    return mu_old, shift, scale_ratio, logdet


def run_annealing(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_particles: int = 256,
    prior_scale: float = _PRIOR_SCALE,
    target_ess_ratio: float = 0.88,
    max_stages: int = 32,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Cross-Fitted Escorted q-Path SMC with Red-Black DE-MC and Cov-RWM rejuvenation."""
    rng = np.random.default_rng(seed)
    lp_vmap = jax.jit(jax.vmap(metered_target.log_prob))
    half = n_particles // 2

    particles = _sample_student_t(rng, n_particles, dim, prior_scale, _PRIOR_DF)
    lp0 = _log_student_t(particles, prior_scale, _PRIOR_DF)
    lp1 = np.array(lp_vmap(jnp.asarray(particles, dtype=jnp.float64)), dtype=np.float64, copy=True)
    lp_cur = lp0.copy()

    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z_hat = 0.0
    beta = 0.0

    for stage in range(1, max_stages + 1):
        if beta >= 1.0:
            break

        # 1. ESS-adaptive step along the nonlinear q-path
        if stage == max_stages:
            beta_next = 1.0
        else:
            lo, hi = beta, 1.0
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                lp_mid = _log_q_path(lp0, lp1, mid)
                lw_cand = log_w + (lp_mid - lp_cur)
                lw_norm = lw_cand - logsumexp(lw_cand)
                ess_cand = 1.0 / np.sum(np.exp(2.0 * lw_norm))
                if ess_cand >= target_ess_ratio * n_particles:
                    lo = mid
                else:
                    hi = mid
            min_step = (1.0 - beta) / max(1, max_stages - stage + 1)
            beta_next = 1.0 if (1.0 - lo) < 1e-3 else max(lo, beta + 0.2 * min_step)
            beta_next = min(beta_next, 1.0)

        # 2. Cross-fitted Escorted Jarzynski affine transport (exact Jacobian, zero in-sample bias)
        if beta_next < 1.0:
            lp_pilot = _log_q_path(lp0, lp1, beta_next)
            lw_pilot = log_w + (lp_pilot - lp_cur)

            lw_b = lw_pilot[half:]
            w_b = np.exp(lw_b - logsumexp(lw_b))
            mu_a, sh_a, sc_a, ld_a = _fit_diag_transport(particles[half:], w_b)

            lw_a = lw_pilot[:half]
            w_a = np.exp(lw_a - logsumexp(lw_a))
            mu_b, sh_b, sc_b, ld_b = _fit_diag_transport(particles[:half], w_a)

            x_tr = np.empty_like(particles)
            x_tr[:half] = mu_a + sh_a + (particles[:half] - mu_a) * sc_a
            x_tr[half:] = mu_b + sh_b + (particles[half:] - mu_b) * sc_b
            logdet_vec = np.empty(n_particles, dtype=np.float64)
            logdet_vec[:half] = ld_a
            logdet_vec[half:] = ld_b

            lp0_tr = _log_student_t(x_tr, prior_scale, _PRIOR_DF)
            lp1_tr = np.array(lp_vmap(jnp.asarray(x_tr, dtype=jnp.float64)), dtype=np.float64, copy=True)
            lp_next = _log_q_path(lp0_tr, lp1_tr, beta_next)
            inc = (lp_next - lp_cur) + logdet_vec
            particles, lp0, lp1 = x_tr, lp0_tr, lp1_tr
        else:
            lp_next = _log_q_path(lp0, lp1, beta_next)
            inc = lp_next - lp_cur

        log_w = log_w + inc
        log_z_hat += float(logsumexp(log_w) - np.log(n_particles))
        beta = beta_next
        lp_cur = lp_next

        # 3. Systematic resampling
        w_norm = np.exp(log_w - logsumexp(log_w))
        idx = _systematic_resample(w_norm, rng)
        particles = particles[idx]
        lp0 = lp0[idx]
        lp1 = lp1[idx]
        lp_cur = lp_cur[idx]
        log_w = np.zeros(n_particles, dtype=np.float64)

        # 4. Rejuvenation at pi_{beta}: Red-Black DE-MC (exact detailed balance) + Cov-RWM
        cov = np.cov(particles.T)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov = cov + 1e-6 * np.eye(dim)
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            chol = np.eye(dim) * (np.std(particles) + 1e-6)
        rw_scale = 0.6 / np.sqrt(dim)

        for step in range(6):
            if step in (0, 2):
                gamma = 1.0 if step == 0 else (2.38 / np.sqrt(2.0 * dim)) * float(rng.uniform(0.7, 1.3))
                for blk in (0, 1):
                    sl_a = slice(0, half) if blk == 0 else slice(half, n_particles)
                    sl_b = slice(half, n_particles) if blk == 0 else slice(0, half)
                    xb = particles[sl_b]
                    na = len(particles[sl_a])
                    r1 = rng.integers(0, len(xb), size=na)
                    r2 = rng.integers(0, len(xb) - 1, size=na)
                    r2 = np.where(r2 >= r1, r2 + 1, r2)
                    prop = particles[sl_a] + gamma * (xb[r1] - xb[r2]) + rng.normal(
                        0.0, 1e-3, size=particles[sl_a].shape
                    )
                    lp0_p = _log_student_t(prop, prior_scale, _PRIOR_DF)
                    lp1_p = np.array(lp_vmap(jnp.asarray(prop, dtype=jnp.float64)), dtype=np.float64, copy=True)
                    lp_t_p = _log_q_path(lp0_p, lp1_p, beta)
                    acc = np.log(rng.uniform(size=na)) < (lp_t_p - lp_cur[sl_a])
                    xa = particles[sl_a]
                    xa[acc] = prop[acc]
                    particles[sl_a] = xa
                    a0 = lp0[sl_a]
                    a0[acc] = lp0_p[acc]
                    lp0[sl_a] = a0
                    a1 = lp1[sl_a]
                    a1[acc] = lp1_p[acc]
                    lp1[sl_a] = a1
                    ac = lp_cur[sl_a]
                    ac[acc] = lp_t_p[acc]
                    lp_cur[sl_a] = ac
            else:
                prop = particles + rw_scale * (rng.normal(size=particles.shape) @ chol.T)
                lp0_p = _log_student_t(prop, prior_scale, _PRIOR_DF)
                lp1_p = np.array(lp_vmap(jnp.asarray(prop, dtype=jnp.float64)), dtype=np.float64, copy=True)
                lp_t_p = _log_q_path(lp0_p, lp1_p, beta)
                acc = np.log(rng.uniform(size=n_particles)) < (lp_t_p - lp_cur)
                particles[acc] = prop[acc]
                lp0[acc] = lp0_p[acc]
                lp1[acc] = lp1_p[acc]
                lp_cur[acc] = lp_t_p[acc]
                ar = float(np.mean(acc))
                if ar > 0.35:
                    rw_scale = min(rw_scale * 1.12, 1.5)
                elif ar < 0.15:
                    rw_scale = max(rw_scale * 0.88, 1e-4)

    return particles, log_w, float(log_z_hat)
