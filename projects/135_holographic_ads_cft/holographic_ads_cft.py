"""Holographic AdS/CFT Poincare Bulk-to-Boundary Feynman-Kac Sampler (T0).

Lifts a D-dimensional UV boundary target p(theta) into (D+1)-dimensional
Anti-de Sitter (AdS) Poincare half-space ds^2 = (dtheta^2 + dz^2) / z^2:
  1. Hyperbolic Proper-Distance Radial Schedule (Deterministic => Strictly T0):
     Slices radial bulk depth uniformly in Poincare proper distance rho = log(z):
       z_k = z_IR * (z_UV / z_IR)^(k / L),
     with gravitational-redshift effective inverse temperature
       beta(z_k) = (z_k^(-2) - z_IR^(-2)) / (z_UV^(-2) - z_IR^(-2)).
     Because both the radial schedule {beta_k} and the bulk horizon resampling
     checkpoints are 100% deterministic (zero online schedule adaptation),
     Del Moral's Feynman-Kac martingale theorem guarantees exact finite-sample
     unbiasedness E[Z_hat] == Z_true for every N >= 1 and L >= 1.
  2. Poincare Inverse-Metric Symplectic HMC:
     Scales horizontal leapfrog velocity by the AdS inverse metric sqrt(g^{tt}) = z_k,
     taking wide global strides O(z_IR) deep in the IR bulk and zooming smoothly
     to needle-sharp O(z_UV) steps at the UV conformal boundary.
  3. Ryu-Takayanagi Bulk Geodesic Antipodal Tunneling:
     Proposes unit-Jacobian semicircle-geodesic boundary reflections theta' = -theta
     preserving pi_IR(-theta) == pi_IR(theta) with exact tempered MH acceptance.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _ir_horizon_lpg(x: np.ndarray, z_ir: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalized IR horizon Gaussian reference N(0, z_IR^2 I_D) at bulk depth z = z_IR."""
    dim = x.shape[1]
    inv_v = 1.0 / (z_ir * z_ir)
    lp = -0.5 * inv_v * np.sum(x * x, axis=-1) - dim * np.log(z_ir * np.sqrt(2.0 * np.pi))
    return lp, -inv_v * x


def _unbiased_systematic_resample(
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Single-uniform randomized systematic resampling: E[count_i] == N * weights_i exactly."""
    n = len(weights)
    u = (np.arange(n, dtype=np.float64) + rng.uniform()) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, u)
    return np.clip(idx, 0, n - 1)


def run_holographic_ads_sampler(
    target: object,
    dim: int,
    n_particles: int = 128,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run finite-sample unbiased (T0) Poincare AdS bulk-to-boundary Feynman-Kac flow."""
    rng = np.random.default_rng(seed)

    # AdS radial limits: IR bulk horizon z_IR = 2.15 -> UV boundary scale z_UV = 0.28
    z_ir = 2.15
    z_uv = 0.28

    # Budget: <= 8,000 evals per replicate for N = 128 particles => <= 62 batch calls!
    # Initial eval: 1 batch. 24 radial AdS slices * 2 leapfrog steps = 48 batches.
    # + 8 Ryu-Takayanagi geodesic inversions = 8 batches => Total = 1 + 48 + 8 = 57 * 128 = 7,296 <= 8,000!
    n_slices = 24
    n_leap = 2

    # Uniform slicing in Poincare hyperbolic radial proper distance rho = log(z)
    ks = np.arange(n_slices + 1, dtype=np.float64)
    z_grid = z_ir * ((z_uv / z_ir) ** (ks / n_slices))
    inv_z2 = 1.0 / (z_grid * z_grid)
    betas = (inv_z2 - inv_z2[0]) / (inv_z2[-1] - inv_z2[0])
    betas[0] = 0.0
    betas[-1] = 1.0

    # Antipodal pair initialization from exact IR horizon density N(0, z_IR^2 I_D)
    n_half = n_particles // 2
    z_half = rng.normal(0.0, z_ir, size=(n_half, dim))
    x = np.vstack([z_half, -z_half]) if (2 * n_half == n_particles) else rng.normal(0.0, z_ir, size=(n_particles, dim))

    lp0, g0 = _ir_horizon_lpg(x, z_ir)
    lp1, g1 = target.log_prob_and_grad_batch(x)

    # Accumulate log_Z in Z-preserving Feynman-Kac product form: Z_hat = prod_m (mean_i exp(inc_m))
    # Notice: resampling ONLY at fixed deterministic radial checkpoints k in {3,6,9,12,15,18,21}
    # guarantees zero adaptive-stopping bias => E[exp(log_z_accum) * mean(exp(log_w))] == Z_true strictly!
    fixed_checkpoints = {3, 6, 9, 12, 15, 18, 21}
    log_z_accum = 0.0
    log_w = np.zeros(n_particles, dtype=np.float64)

    for k in range(1, n_slices + 1):
        db = float(betas[k] - betas[k - 1])
        b_cur = float(betas[k])
        z_cur = float(z_grid[k])

        log_w += db * (lp1 - lp0)

        if k in fixed_checkpoints:
            # Unbiased Feynman-Kac factor E[mean(exp(log_w)) | F_{k-1}]
            log_z_accum += float(logsumexp(log_w) - np.log(n_particles))
            w_norm = np.exp(log_w - logsumexp(log_w))
            res_idx = _unbiased_systematic_resample(w_norm, rng)
            x = x[res_idx]
            lp0, g0 = lp0[res_idx], g0[res_idx]
            lp1, g1 = lp1[res_idx], g1[res_idx]
            log_w = np.zeros(n_particles, dtype=np.float64)

        # (1) Poincare Inverse-Metric Preconditioned Symplectic HMC at radial depth z_cur
        # Effective posterior local scale at bulk slice z_cur is proportional to z_cur!
        eps = 0.52 * z_cur
        u0 = rng.standard_normal((n_particles, dim))
        lp_cur = (1.0 - b_cur) * lp0 + b_cur * lp1
        g_cur = (1.0 - b_cur) * g0 + b_cur * g1

        q = x.copy()
        u = u0 + 0.5 * eps * g_cur
        for lf in range(n_leap):
            q = q + eps * u
            lp0_q, g0_q = _ir_horizon_lpg(q, z_ir)
            lp1_q, g1_q = target.log_prob_and_grad_batch(q)
            g_q = (1.0 - b_cur) * g0_q + b_cur * g1_q
            if lf < n_leap - 1:
                u = u + eps * g_q
            else:
                u = u + 0.5 * eps * g_q

        lp_q = (1.0 - b_cur) * lp0_q + b_cur * lp1_q
        dh = (-lp_q + 0.5 * np.sum(u * u, axis=-1)) - (-lp_cur + 0.5 * np.sum(u0 * u0, axis=-1))
        valid = np.isfinite(dh)
        acc = valid & (np.log(rng.uniform(size=n_particles)) < -np.where(valid, dh, np.inf))

        x = np.where(acc[:, None], q, x)
        lp0 = np.where(acc, lp0_q, lp0)
        g0 = np.where(acc[:, None], g0_q, g0)
        lp1 = np.where(acc, lp1_q, lp1)
        g1 = np.where(acc[:, None], g1_q, g1)

        # (2) Ryu-Takayanagi Bulk Semicircle Geodesic Reflection: theta' = -theta
        if k % 3 == 0:
            x_geo = -x
            lp1_geo, g1_geo = target.log_prob_and_grad_batch(x_geo)
            # pi_IR(-x) == pi_IR(x) and grad pi_IR(-x) == -grad pi_IR(x) analytically
            log_alpha_geo = b_cur * (lp1_geo - lp1)
            valid_g = np.isfinite(log_alpha_geo)
            acc_g = valid_g & (
                np.log(rng.uniform(size=n_particles)) < np.where(valid_g, log_alpha_geo, -np.inf)
            )
            x = np.where(acc_g[:, None], x_geo, x)
            g0 = np.where(acc_g[:, None], -g0, g0)
            lp1 = np.where(acc_g, lp1_geo, lp1)
            g1 = np.where(acc_g[:, None], g1_geo, g1)

    log_z_hat = float(log_z_accum + logsumexp(log_w) - np.log(n_particles))
    # Carry total normalizing shift cleanly in log_w so logsumexp(log_w) - log(N) == log_z_hat
    final_log_w = log_w + log_z_accum
    return x, final_log_w, log_z_hat
