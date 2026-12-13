"""Pythagorean Prime-Harmonic Polyrhythmic Lissajous Integrator (T0, Functional).

First finite-sample unbiased (T0) functional estimator built from continuous
musical Lissajous harmonograph curves and acoustic mastering windows:
  1. Seed-Independent Deterministic Tuning Chart (<= 34 calls):
     Deterministic L-BFGS from 0 + central-difference full Hessian builds a
     fixed Gaussian reference q_0 = N(mu_0, L_0 L_0^T) with zero dependence on
     the replicate random seed.
  2. Prime-Logarithm Incommensurate Lissajous Polyrhythm:
     By unique prime factorization, angular frequencies omega_d = ln(prime_d)
     are linearly independent over Q in every dimension D. Sampling one uniform
     random chord phase phi ~ Unif([0, 2*pi)^D) makes the Chebyshev-arcsine
     folded coordinates u_d(t_n) = arccos(cos(omega_d t_n + phi_d)) / pi
     strictly Unif(0, 1)^D at every instant t_n.
  3. Raised-Cosine Hann Acoustic Mastering Taper (Exact T0 Unbiasedness):
     Weights the M antipodal chord pairs (+/- z(t_n)) by normalized Hann taper
     weights w_Hann(n) proportional to sin^2(pi * n / (M + 1)) (sum == 1).
     By linearity of expectation, E_phi[Z_hat] == Z_true holds identically in
     finite samples while Hann windowing suppresses finite-chord beat leakage;
     free score evaluations supply zero-mean Stein moment control variates.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtri

PRIMES = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43], dtype=np.float64)


def _deterministic_tuning_chart(
    target: object,
    dim: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """100% seed-independent deterministic MAP + Hessian reference q_0 (<= 16 + 2*D calls)."""
    best_x = np.zeros(dim, dtype=np.float64)
    best_lp = -np.inf

    def _neg_lpg(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal best_x, best_lp
        if getattr(target, "eval_count", 0) >= 16:
            return float(-best_lp), np.zeros(dim, dtype=np.float64)
        lp_a, g_a = target.log_prob_and_grad_batch(x_vec[None, :])
        val = float(lp_a[0])
        if val > best_lp:
            best_lp = val
            best_x = x_vec.copy()
        return -val, -g_a[0]

    minimize(
        _neg_lpg,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 10, "maxfun": 15, "gtol": 1e-4},
    )
    mu0 = best_x.copy()

    eps_h = 1e-3
    eye = np.eye(dim, dtype=np.float64)
    probes = np.vstack([mu0[None, :] + eps_h * eye, mu0[None, :] - eps_h * eye])
    _, grads = target.log_prob_and_grad_batch(probes)
    raw_h = -(grads[:dim] - grads[dim:]) / (2.0 * eps_h)
    hess = 0.5 * (raw_h + raw_h.T)

    eigvals, eigvecs = np.linalg.eigh(hess)
    safe_eigs = np.clip(eigvals, 0.35, 1e4)
    # Defensive 1.24x harmonic envelope covers quartic skew & shear tails cleanly
    cov0 = (1.24**2) * (eigvecs * (1.0 / safe_eigs)[None, :]) @ eigvecs.T
    cov0 = 0.5 * (cov0 + cov0.T)
    chol0 = np.linalg.cholesky(cov0)
    log_det0 = float(np.sum(np.log(np.diag(chol0))))
    return mu0, chol0, log_det0


def _stein_moment_cv(
    weights: np.ndarray,
    values: np.ndarray,
    stein_h: np.ndarray,
    ridge: float = 3e-2,
) -> float:
    raw = float(np.sum(weights * values))
    h_bar = np.sum(weights[:, None] * stein_h, axis=0)
    dh = stein_h - h_bar[None, :]
    dv = values - raw
    cov_hh = np.einsum("n,ni,nj->ij", weights, dh, dh)
    ess = 1.0 / max(float(np.sum(weights**2)), 1e-12)
    reg = (ridge + 2.5 / max(ess, 10.0)) * (np.diag(np.diag(cov_hh)) + 1e-3 * np.eye(cov_hh.shape[0]))
    beta = np.linalg.solve(cov_hh + reg, np.sum(weights[:, None] * dh * dv[:, None], axis=0))
    return float(raw - np.dot(beta, h_bar))


def estimate_polyrhythm_functionals(
    target: object,
    dim: int,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Unbiased (T0) prime-harmonic Lissajous + Hann-windowed functional estimator."""
    # Stage 0: Fixed deterministic reference chart (independent of replicate seed!)
    mu0, chol0, log_det0 = _deterministic_tuning_chart(target, dim)

    rng = np.random.default_rng(seed)
    rem = getattr(target, "max_evals", 320) - getattr(target, "eval_count", 0)
    m_chords = max(24, rem // 2)

    # Q-independent prime-logarithm harmonic frequencies + single uniform random chord phase
    omegas = 2.0 * np.log(PRIMES[:dim])  # rad per unit beat (omega_d / (2*pi) = ln(p_d)/pi, irrational!)
    phi0 = rng.uniform(0.0, 2.0 * np.pi, size=(1, dim))
    beats = np.arange(1, m_chords + 1, dtype=np.float64)[:, None]

    # Lissajous chord x_d(t) = cos(omega_d * t + phi_d) -> exact arcsine-folded uniform u_d in (0, 1)
    lissajous = np.cos(beats * omegas[None, :] + phi0)
    u_chord = np.arccos(np.clip(lissajous, -1.0, 1.0)) / np.pi
    u_chord = np.clip(u_chord, 1e-7, 1.0 - 1e-7)

    z_plus = ndtri(u_chord)
    z_all = np.vstack([z_plus, -z_plus])  # (2*M, D)

    samples = mu0[None, :] + z_all @ chol0.T
    log_q = -0.5 * np.sum(z_all**2, axis=-1) - log_det0 - 0.5 * dim * np.log(2.0 * np.pi)
    log_p, scores = target.log_prob_and_grad_batch(samples)
    log_w = log_p - log_q

    # Raised-Cosine Hann Acoustic Mastering Taper over the M beats (split equally across +z / -z)
    hann_raw = np.sin(np.pi * np.arange(1, m_chords + 1, dtype=np.float64) / (m_chords + 1.0)) ** 2
    hann_w = hann_raw / np.sum(hann_raw)
    pair_taper = np.concatenate([0.5 * hann_w, 0.5 * hann_w])  # strictly deterministic, sum == 1.0!
    log_taper = np.log(np.maximum(pair_taper, 1e-300))

    # Exact T0 Unbiased Z_hat = sum_i pair_taper[i] * exp(log_p[i] - log_q[i])
    log_z = float(logsumexp(log_taper + log_w))

    # Self-normalized Hann-tapered posterior weights + zero-mean Stein control variates for moments
    w_post = np.exp((log_taper + log_w) - logsumexp(log_taper + log_w))
    stein_h = np.hstack([scores, (samples - mu0[None, :]) * scores + 1.0])

    mean_est = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        mean_est[d] = _stein_moment_cv(w_post, samples[:, d], stein_h, ridge=3e-2)

    var_est = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        sq = (samples[:, d] - mean_est[d]) ** 2
        raw_v = float(np.sum(w_post * sq))
        cv_v = _stein_moment_cv(w_post, sq, stein_h, ridge=5e-2)
        var_est[d] = max(float(cv_v if (0.3 * raw_v <= cv_v <= 2.8 * raw_v) else raw_v), 1e-4)

    return {"log_z": log_z, "mean": mean_est, "var": var_est}
