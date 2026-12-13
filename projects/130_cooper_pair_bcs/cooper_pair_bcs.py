"""Superconducting BCS Cooper-Pair Antipodal AIS Sampler (T2).

Models posterior particles as N/2 momentum-locked BCS Cooper pairs
(theta_{i,+}, theta_{i,-}) condensing from a calibrated Fermi-surface Gaussian
reference pi_0(theta) = N(mu_F, Sigma_F):
  1. Fermi-Surface Calibration:
     Antipodal pilot probes estimate the global condensate center mu_F and
     anisotropic Cholesky metric L_F before cooling begins.
  2. Stratified BCS Singlet Initialization:
     Forms N/2 exact antipodal pairs theta_{i,+/-} = mu_F +/- L_F z_i with
     stratified chi-squared radial shells, eliminating odd-moment reference noise
     while preserving exact marginal draws from pi_0.
  3. ESS-Adaptive Critical-Temperature Schedule + Opposite-Momentum Leapfrog +
     Andreev Hole Retro-Reflection:
     Bisects cached log-density ratios (0 extra target calls) to maintain high
     per-stage conditional ESS, evolves paired walkers with opposite whitened
     momenta (+u_i, -u_i) under preconditioned HMC, and applies exact
     pi_0-measure-preserving Andreev reflections theta' = 2*mu_F - theta to
     equilibrate asymmetric vortices across barriers.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaincinv, logsumexp


def _calibrate_fermi_surface(
    target: object,
    dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Estimate Fermi-surface center mu_F and metric L_F from antipodal pilot probes."""
    n_half = 512
    scale_p = 2.1
    z_half = rng.normal(0.0, scale_p, size=(n_half, dim))
    probes = np.vstack([z_half, -z_half])
    lq_p = -0.5 * np.sum((probes / scale_p) ** 2, axis=-1) - dim * np.log(
        scale_p * np.sqrt(2.0 * np.pi)
    )
    lp_p = target.log_prob_batch(probes)

    # Tempered self-normalized weights to capture all vortices without single-point collapse
    lw = 0.55 * (lp_p - lq_p)
    w = np.exp(lw - logsumexp(lw))

    mu_f = np.sum(w[:, None] * probes, axis=0)
    diff = probes - mu_f[None, :]
    cov_f = 1.30 * np.einsum("n,ni,nj->ij", w, diff, diff) + 0.18 * np.eye(dim)
    cov_f = 0.5 * (cov_f + cov_f.T)
    chol_f = np.linalg.cholesky(cov_f)
    inv_chol_f = np.linalg.inv(chol_f)
    log_det_f = float(np.sum(np.log(np.diag(chol_f))))
    return mu_f, chol_f, inv_chol_f, log_det_f


def _fermi_lpg(
    x: np.ndarray,
    mu_f: np.ndarray,
    inv_chol_f: np.ndarray,
    log_det_f: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact log-density and score of N(mu_F, L_F L_F^T)."""
    dim = x.shape[1]
    diff = x - mu_f[None, :]
    white = diff @ inv_chol_f.T
    lp = -0.5 * np.sum(white**2, axis=-1) - log_det_f - 0.5 * dim * np.log(2.0 * np.pi)
    grad = -(white @ inv_chol_f)
    return lp, grad


def _stratified_cooper_singlets(
    n_pairs: int,
    dim: int,
    mu_f: np.ndarray,
    chol_f: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw N = 2*n_pairs exact marginals from N(mu_F, Sigma_F) as antipodal Cooper pairs."""
    # Stratified quantiles u_i in ((i + U_i) / n_pairs) mapped through Chi^2_dim inverse CDF
    u = (np.arange(n_pairs, dtype=np.float64) + rng.uniform(size=n_pairs)) / n_pairs
    u = np.clip(u, 1e-9, 1.0 - 1e-9)
    radii = np.sqrt(2.0 * gammaincinv(0.5 * dim, u))
    rng.shuffle(radii)

    dirs = rng.standard_normal((n_pairs, dim))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-15
    z_half = dirs * radii[:, None]

    disp = z_half @ chol_f.T
    x_plus = mu_f[None, :] + disp
    x_minus = mu_f[None, :] - disp
    return np.vstack([x_plus, x_minus])


def _next_adaptive_beta(
    beta_cur: float,
    log_ratio: np.ndarray,
    target_cess_frac: float = 0.86,
    min_step: float = 0.025,
) -> float:
    """Choose next superconducting temperature beta via cached CESS bisection (0 target calls)."""
    if beta_cur >= 1.0:
        return 1.0

    def _cess(db: float) -> float:
        inc = db * log_ratio
        inc -= np.max(inc)
        w = np.exp(inc)
        s1 = float(np.sum(w))
        s2 = float(np.sum(w * w))
        return (s1 * s1) / (len(log_ratio) * max(s2, 1e-30))

    if _cess(1.0 - beta_cur) >= target_cess_frac:
        return 1.0

    lo, hi = 0.0, 1.0 - beta_cur
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if _cess(mid) >= target_cess_frac:
            lo = mid
        else:
            hi = mid
    return float(min(1.0, beta_cur + max(lo, min_step)))


def run_cooper_pair_bcs(
    target: object,
    dim: int,
    n_particles: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run BCS Cooper-pair antipodal AIS with Andreev hole retro-reflection."""
    rng = np.random.default_rng(seed)
    n_pairs = n_particles // 2

    # Stage 1: Calibrate Fermi surface (1,024 calls)
    mu_f, chol_f, inv_chol_f, log_det_f = _calibrate_fermi_surface(target, dim, rng)

    # Stage 2: Initialize stratified BCS Cooper pairs (512 calls)
    x = _stratified_cooper_singlets(n_pairs, dim, mu_f, chol_f, rng)
    lp0, g0 = _fermi_lpg(x, mu_f, inv_chol_f, log_det_f)
    lp1, g1 = target.log_prob_and_grad_batch(x)
    log_w = np.zeros(n_particles, dtype=np.float64)

    # Budget check: 30,000 - 1,536 = 28,464 remaining -> up to 55 batch calls of 512
    # Each cooling stage uses 2 leapfrog calls + (1 Andreev call on even stages) <= 3 calls
    # Cap at 18 stages -> <= 45 * 512 = 23,040 calls (total <= 24,576 <= 30,000)
    beta = 0.0
    max_stages = 20
    n_leap = 2
    log_z_accum = 0.0

    for stage in range(max_stages):
        remaining_stages = max_stages - stage
        min_db = (1.0 - beta) / remaining_stages
        beta_next = _next_adaptive_beta(beta, lp1 - lp0, target_cess_frac=0.84, min_step=min_db)
        if stage == max_stages - 1:
            beta_next = 1.0

        db = beta_next - beta
        log_w += db * (lp1 - lp0)
        beta = beta_next

        # Superconducting condensate systematic resampling when ESS drops below 0.70 * N
        lw_shift = log_w - logsumexp(log_w)
        w_norm = np.exp(lw_shift)
        ess_cur = 1.0 / float(np.sum(w_norm * w_norm))
        if ess_cur < 0.70 * n_particles:
            log_z_accum += float(logsumexp(log_w) - np.log(n_particles))
            u_sys = (np.arange(n_particles, dtype=np.float64) + rng.uniform()) / n_particles
            cdf = np.cumsum(w_norm)
            cdf[-1] = 1.0
            res_idx = np.searchsorted(cdf, u_sys)
            x = x[res_idx]
            lp0, g0 = lp0[res_idx], g0[res_idx]
            lp1, g1 = lp1[res_idx], g1[res_idx]
            log_w = np.zeros(n_particles, dtype=np.float64)

        # Rejuvenate at current beta (including final stage to diversify resampled cloud!)
        rem_calls = getattr(target, "max_evals", 30_000) - getattr(target, "eval_count", 0)
        if rem_calls < (n_leap + 1) * n_particles:
            break

        # (A) Opposite-Momentum (+k, -k) Preconditioned Leapfrog HMC
        eps = 0.46 * (1.0 - 0.42 * np.sqrt(beta))
        u_half = rng.standard_normal((n_pairs, dim))
        u0 = np.vstack([u_half, -u_half])  # BCS opposite-wavevector momentum locking!

        lp_cur = (1.0 - beta) * lp0 + beta * lp1
        g_cur = (1.0 - beta) * g0 + beta * g1

        q = x.copy()
        u = u0 + 0.5 * eps * (g_cur @ chol_f)
        for lf in range(n_leap):
            q = q + eps * (u @ chol_f.T)
            lp0_q, g0_q = _fermi_lpg(q, mu_f, inv_chol_f, log_det_f)
            lp1_q, g1_q = target.log_prob_and_grad_batch(q)
            g_q = (1.0 - beta) * g0_q + beta * g1_q
            if lf < n_leap - 1:
                u = u + eps * (g_q @ chol_f)
            else:
                u = u + 0.5 * eps * (g_q @ chol_f)

        lp_q = (1.0 - beta) * lp0_q + beta * lp1_q
        dh = (-lp_q + 0.5 * np.sum(u**2, axis=-1)) - (-lp_cur + 0.5 * np.sum(u0**2, axis=-1))
        valid = np.isfinite(dh)
        acc = valid & (np.log(rng.uniform(size=n_particles)) < -np.where(valid, dh, np.inf))

        x = np.where(acc[:, None], q, x)
        lp0 = np.where(acc, lp0_q, lp0)
        g0 = np.where(acc[:, None], g0_q, g0)
        lp1 = np.where(acc, lp1_q, lp1)
        g1 = np.where(acc[:, None], g1_q, g1)

        # (B) Andreev Antipodal Hole Retro-Reflection: theta' = 2*mu_F - theta
        # Exact symmetry pi_0(2*mu_F - theta) == pi_0(theta) & |det(-I)| = 1!
        if (stage % 2 == 0) and (beta < 0.999):
            x_hole = 2.0 * mu_f[None, :] - x
            lp1_h, g1_h = target.log_prob_and_grad_batch(x_hole)
            # lp0(x_hole) == lp0(x) and g0(x_hole) == -g0(x) analytically!
            log_alpha_h = beta * (lp1_h - lp1)
            valid_h = np.isfinite(log_alpha_h)
            acc_h = valid_h & (
                np.log(rng.uniform(size=n_particles)) < np.where(valid_h, log_alpha_h, -np.inf)
            )
            x = np.where(acc_h[:, None], x_hole, x)
            g0 = np.where(acc_h[:, None], -g0, g0)
            lp1 = np.where(acc_h, lp1_h, lp1)
            g1 = np.where(acc_h[:, None], g1_h, g1)

        if beta >= 1.0:
            break

    log_z_hat = float(log_z_accum + logsumexp(log_w) - np.log(n_particles))
    return x, log_w, log_z_hat
