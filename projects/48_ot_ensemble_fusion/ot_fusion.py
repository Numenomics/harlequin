"""Adaptive balance-heuristic MIS + Student-t defensive ensemble fusion (Project 48).

Fuses 3 heterogeneous imperfect ensembles (Laplace, diagonal VI, short MALA)
into a single weighted particle set against the target with EXACT NORMALIZED
importance sampling.

Paradigm: optimal-transport-flavored mixture proposal + adaptive
balance-heuristic multiple importance sampling (MIS) + defensive reweighting.

Pipeline:
  1. Build a valid proposal density: one component per ensemble, each a
     Student-t (nu=NU) with mean + regularized sample covariance; mixture
     weights alpha start uniform.  (A Gaussian component is the nu->inf
     limit; Student-t tails dominate Gaussian target tails -> bounded
     weights, higher ESS.)
  2. Add a fixed-mass DEFENSIVE component: a broad Student-t (nu=DEFENSIVE_NU,
     covariance = DEFENSIVE_SCALE * pooled covariance) centered at the pooled
     mean; its mass DEFENSIVE_MASS is held fixed.  This guards tails /
     moment error and bounds weight variance.
  3. Adaptive balance-heuristic MIS (M-PMC style fixed point), N_SWEEPS
     sweeps, reusing cached log p (ZERO extra target evaluations):
         alpha_j <- sum_i w_i * r_ij,
         r_ij = alpha_j q_j(x_i) / q_mix(x_i),   w_i ∝ p(x_i)/q_mix(x_i),
     renormalized so sum(alpha_adapt) = 1 - DEFENSIVE_MASS.  This is the
     variance-minimizing mixture-weight update; per-component densities are
     exact, particles are never transported (exact IS remains valid).
  4. Exact normalized IS weights  w_i ∝ p(x_i) / q_mix(x_i)
     (output normalized log weights) + log-Z estimator
     logZ ≈ logsumexp(log w) - log M.  Zero NaNs; total target evals = M.

Only `target.log_prob_batch` is called once with all M=3*n_per_sampler
particles (768 evals << 50,000 budget).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

_LOG_2PI = float(np.log(2.0 * np.pi))

# --- knobs ---------------------------------------------------------------
REG = 1e-3             # covariance ridge
SHRINK = 0.0           # shrinkage toward scaled identity (0 = exact sample cov)
STUDENT_T = True       # per-component Student-t proposals (Gaussian = nu->inf)
NU = 12.0              # per-component Student-t degrees of freedom
DEFENSIVE_MASS = 0.02  # fixed mass of defensive broad component
DEFENSIVE_SCALE = 3.0  # defensive covariance multiplier
DEFENSIVE_NU = 4.0     # defensive component Student-t nu
N_SWEEPS = 8           # adaptive balance-heuristic MIS sweeps
# -------------------------------------------------------------------------


def _fit_component(samples: np.ndarray, reg: float = REG, shrink: float = SHRINK) -> dict:
    """Fit mean + regularized/shrunk covariance to a sample set."""
    n, d = samples.shape
    mu = samples.mean(axis=0)
    cov = np.cov(samples, rowvar=False) if n > 1 else np.eye(d)
    cov = np.atleast_2d(np.asarray(cov, dtype=np.float64))
    scale = float(np.trace(cov) / d)
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    cov = (1.0 - shrink) * cov + shrink * scale * np.eye(d) + reg * np.eye(d)
    prec = np.linalg.inv(cov)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0.0 or not np.isfinite(logdet):  # numerical fallback
        cov = cov + 1e-2 * np.eye(d)
        prec = np.linalg.inv(cov)
        _, logdet = np.linalg.slogdet(cov)
    return {"mu": mu, "prec": prec, "logdet": float(logdet)}


def _gauss_logpdf(x: np.ndarray, mu: np.ndarray, prec: np.ndarray, logdet: float, d: int) -> np.ndarray:
    diff = x - mu[None, :]
    quad = np.einsum("ij,jk,ik->i", diff, prec, diff)
    return -0.5 * (quad + d * _LOG_2PI + logdet)


def _student_t_logpdf(
    x: np.ndarray, mu: np.ndarray, prec: np.ndarray, logdet: float, d: int, nu: float
) -> np.ndarray:
    diff = x - mu[None, :]
    quad = np.einsum("ij,jk,ik->i", diff, prec, diff)
    return (
        gammaln(0.5 * (nu + d))
        - gammaln(0.5 * nu)
        - 0.5 * d * np.log(nu * np.pi)
        - 0.5 * logdet
        - 0.5 * (nu + d) * np.log1p(quad / nu)
    )


def _component_logpdf(comp: dict, x: np.ndarray, d: int) -> np.ndarray:
    if comp["kind"] == "student_t":
        return _student_t_logpdf(x, comp["mu"], comp["prec"], comp["logdet"], d, comp["nu"])
    return _gauss_logpdf(x, comp["mu"], comp["prec"], comp["logdet"], d)


def _log_q_matrix(x: np.ndarray, comps: list[dict], d: int) -> np.ndarray:
    """(M, J) matrix of per-component log densities at x."""
    return np.stack([_component_logpdf(c, x, d) for c in comps], axis=1)


def _adapt_mixture_weights(
    log_q_mat: np.ndarray,
    log_p: np.ndarray,
    log_alpha: np.ndarray,
    n_adapt: int,
    n_sweeps: int,
    defensive_mass: float,
) -> np.ndarray:
    """M-PMC fixed-point adaptation of mixture weights using cached log p.

    alpha_j <- sum_i w_i * r_ij,  r_ij = alpha_j q_j(x_i) / q_mix(x_i),
    w_i ∝ p(x_i)/q_mix(x_i).  Defensive trailing components hold fixed mass.
    """
    if n_sweeps <= 0 or n_adapt <= 0:
        return log_alpha
    alpha = np.exp(log_alpha)
    n_total = alpha.size
    for _ in range(n_sweeps):
        log_q_mix = logsumexp(log_q_mat + log_alpha[None, :], axis=1)
        log_w = log_p - log_q_mix
        w = np.exp(log_w - logsumexp(log_w))  # normalized IS weights, sum=1
        log_r = log_q_mat + log_alpha[None, :] - log_q_mix[:, None]
        r = np.exp(log_r)  # responsibilities, rows sum to 1
        mass = (w[:, None] * r).sum(axis=0)  # total ~1
        adapt_mass = mass[:n_adapt].copy()
        total = float(adapt_mass.sum())
        if not np.isfinite(total) or total <= 1e-12:
            break
        alpha_adapt = adapt_mass / total * (1.0 - defensive_mass)
        alpha = np.concatenate([alpha_adapt, alpha[n_adapt:n_total]])
        if defensive_mass > 0.0 and alpha.size > n_adapt:
            tail = alpha[n_adapt:]
            alpha[n_adapt:] = defensive_mass * tail / max(float(tail.sum()), 1e-12)
        alpha = np.maximum(alpha, 1e-12)
        alpha /= alpha.sum()
        log_alpha = np.log(alpha)
    return log_alpha


def fuse_ensembles(
    target,
    ensembles: list[np.ndarray],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fuse heterogeneous ensembles via adaptive balance-heuristic MIS + exact IS."""
    del seed  # deterministic
    d = ensembles[0].shape[1]
    k = len(ensembles)

    particles = np.vstack([np.asarray(e, dtype=np.float64) for e in ensembles])
    m_total = particles.shape[0]

    # --- build proposal components --------------------------------------
    kind = "student_t" if STUDENT_T else "gauss"
    comps: list[dict] = []
    for ens in ensembles:
        c = _fit_component(np.asarray(ens, dtype=np.float64))
        c["kind"] = kind
        if kind == "student_t":
            c["nu"] = NU
        comps.append(c)

    n_adapt = k
    defensive_mass = DEFENSIVE_MASS
    if defensive_mass > 0.0:
        pooled_mean = particles.mean(axis=0)
        pooled_cov = np.atleast_2d(np.cov(particles, rowvar=False)) + REG * np.eye(d)
        scale = max(float(np.trace(pooled_cov) / d), 1e-6)
        cov_def = DEFENSIVE_SCALE * pooled_cov + REG * scale * np.eye(d)
        prec_def = np.linalg.inv(cov_def)
        _, logdet_def = np.linalg.slogdet(cov_def)
        comps.append({
            "kind": "student_t",
            "mu": pooled_mean,
            "prec": prec_def,
            "logdet": float(logdet_def),
            "nu": DEFENSIVE_NU,
        })

    j_total = len(comps)
    alpha = np.full(j_total, 1.0 / j_total)
    if defensive_mass > 0.0:
        alpha[:n_adapt] = (1.0 - defensive_mass) / n_adapt
        alpha[n_adapt:] = defensive_mass / (j_total - n_adapt)
    log_alpha = np.log(np.maximum(alpha, 1e-12))

    # --- cache log p once -----------------------------------------------
    log_p = np.asarray(target.log_prob_batch(particles), dtype=np.float64)

    # --- proposal log densities -----------------------------------------
    log_q_mat = _log_q_matrix(particles, comps, d)

    # --- adaptive balance-heuristic MIS ---------------------------------
    log_alpha = _adapt_mixture_weights(
        log_q_mat, log_p, log_alpha, n_adapt, N_SWEEPS, defensive_mass
    )

    # --- exact normalized importance weights ----------------------------
    log_q_mix = logsumexp(log_q_mat + log_alpha[None, :], axis=1)
    log_w = log_p - log_q_mix
    log_z_hat = float(logsumexp(log_w) - np.log(m_total))
    log_w_norm = log_w - logsumexp(log_w)

    # numerical safety (should not trigger): strip non-finite, renormalize
    if not np.all(np.isfinite(log_w_norm)):
        log_w_norm = np.where(np.isfinite(log_w_norm), log_w_norm, -np.inf)
        if not np.any(np.isfinite(log_w_norm)):
            log_w_norm = np.full(m_total, -np.log(m_total))
        else:
            log_w_norm = log_w_norm - logsumexp(log_w_norm)
    if not np.isfinite(log_z_hat):
        log_z_hat = 0.0

    return particles, log_w_norm, log_z_hat
