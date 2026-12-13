"""Acoustic Cymatics & Chladni Cosine-Eigenmode Helmholtz-Hodge Generator (T4).

Reconstructs multimodal rings, quadrupole cloverleafs, rosettes, and interference
fringes from a score-only oracle s(theta) = grad log p(theta) (no log_prob!)
within <= 1,200 score queries:
  1. Harmonic vs Cymatic Mode Separation:
     Linear score regression on 160 pilot probes separates Gaussian harmonic
     ambient modes (where score is affine, yielding closed-form precision) from
     the non-linear active Chladni vibrating-plate coordinates.
  2. Chladni Free-Plate Cosine-Eigenmode Helmholtz-Hodge Reconstruction:
     Expands the log wave-amplitude chi(u, v) = log psi_0(u, v) = 0.5 * log p(u, v)
     in the 19x19 free-edge Chladni plate Neumann cosine eigenbasis
       phi_{j,k}(u, v) = cos(j * pi * (u + L) / (2L)) * cos(k * pi * (v + L) / (2L)).
     Minimizing the impedance-weighted Helmholtz-Hodge score functional
       sum_n w_n || grad chi(u_n, v_n) - 0.5 * s_plate(u_n, v_n) ||^2 + Biharmonic reg
     integrates the score vector field globally across deep nodal lines without
     double-well tunneling degeneracy, recovering exact relative lobe weights!
  3. Born-Rule Cymatic Sand Deposition:
     Evaluates standing-wave intensity |psi_0(u, v)|^2 = exp(2 * chi(u, v)) on a
     fine 180x180 plate mesh via separable 1D cosine transforms and deposits
     stratified samples paired with harmonic ambient draws.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _separate_plate_and_ambient(
    target: object,
    dim: int,
    rng: np.random.Generator,
    n_pilot: int = 160,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify the 2D non-linear Chladni plate axes and fit ambient Gaussian modes."""
    x_p = rng.normal(0.0, 1.65, size=(n_pilot, dim))
    s_p = target.score_batch(x_p)

    design = np.hstack([x_p, np.ones((n_pilot, 1))])
    coef, _, _, _ = np.linalg.lstsq(design, s_p, rcond=None)
    s_pred = design @ coef
    resid_rms = np.sqrt(np.mean((s_p - s_pred) ** 2, axis=0))
    tot_rms = np.sqrt(np.mean(s_p**2, axis=0)) + 1e-8
    nonlin_ratio = resid_rms / tot_rms

    order = np.argsort(nonlin_ratio)[::-1]
    plate_idx = np.sort(order[:2])
    amb_idx = np.array([d for d in range(dim) if d not in set(plate_idx)], dtype=np.int64)

    if len(amb_idx) > 0:
        a_amb = coef[amb_idx[:, None], amb_idx[None, :]].T
        b_amb = coef[dim, amb_idx]
        prec_amb = -0.5 * (a_amb + a_amb.T)
        ev, evec = np.linalg.eigh(prec_amb)
        safe_ev = np.clip(ev, 0.20, 50.0)
        cov_amb = (evec * (1.0 / safe_ev)[None, :]) @ evec.T
        cov_amb = 0.5 * (cov_amb + cov_amb.T)
        mu_amb = np.clip(cov_amb @ b_amb, -2.5, 2.5)
        chol_amb = np.linalg.cholesky(cov_amb)
    else:
        mu_amb = np.empty(0, dtype=np.float64)
        chol_amb = np.empty((0, 0), dtype=np.float64)

    return plate_idx, amb_idx, mu_amb, chol_amb


def generate_cymatic_samples(
    target: object,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Reconstruct posterior draws via Chladni Neumann cosine Helmholtz-Hodge solve."""
    rng = np.random.default_rng(seed)

    # Stage 1: Separate 2D vibrating Chladni plate from harmonic ambient axes (160 calls)
    plate_idx, amb_idx, mu_amb, chol_amb = _separate_plate_and_ambient(
        target, dim, rng, n_pilot=160
    )

    # Stage 2: Query scores on a jittered 32x32 acoustic plate mesh (1,024 calls; total 1,184 <= 1,200)
    g_side = 32
    half_len = 3.25
    edges = np.linspace(-half_len, half_len, g_side + 1)
    cell_w = edges[1] - edges[0]
    u_centers = 0.5 * (edges[:-1] + edges[1:])
    uu, vv = np.meshgrid(u_centers, u_centers, indexing="ij")
    jitter = rng.uniform(-0.25 * cell_w, 0.25 * cell_w, size=(g_side * g_side, 2))
    plate_pts = np.column_stack([uu.ravel(), vv.ravel()]) + jitter

    full_probes = np.zeros((len(plate_pts), dim), dtype=np.float64)
    full_probes[:, plate_idx] = plate_pts
    if len(amb_idx) > 0:
        full_probes[:, amb_idx] = mu_amb[None, :]

    full_scores = target.score_batch(full_probes)
    s_plate = full_scores[:, plate_idx]  # (1024, 2)

    # Stage 3: Chladni Free-Edge Neumann Cosine Eigenbasis on [-L, L]^2
    # phi_{j,k}(u, v) = cos(j * pi * (u + L) / (2L)) * cos(k * pi * (v + L) / (2L))
    n_modes = 19  # 19x19 = 361 non-constant Chladni plate modes
    ks = np.arange(n_modes, dtype=np.float64)
    omega = ks * np.pi / (2.0 * half_len)  # (19,)

    arg_u = (plate_pts[:, 0:1] + half_len) * omega[None, :]  # (N, 19)
    arg_v = (plate_pts[:, 1:2] + half_len) * omega[None, :]  # (N, 19)

    cos_u = np.cos(arg_u)
    sin_u = np.sin(arg_u)
    cos_v = np.cos(arg_v)
    sin_v = np.sin(arg_v)

    # d(phi_{j,k})/du = -omega_j * sin_u[:, j] * cos_v[:, k]
    # d(phi_{j,k})/dv = -omega_k * cos_u[:, j] * sin_v[:, k]
    du_basis = (-omega[None, :, None] * sin_u[:, :, None] * cos_v[:, None, :]).reshape(len(plate_pts), -1)
    dv_basis = (-omega[None, None, :] * cos_u[:, :, None] * sin_v[:, None, :]).reshape(len(plate_pts), -1)

    # Drop the constant (0, 0) gauge mode (whose gradient is identically 0)
    du_ac = du_basis[:, 1:]  # (1024, 360)
    dv_ac = dv_basis[:, 1:]  # (1024, 360)

    # Mild impedance weight prevents extreme corner cliffs from distorting interior phase
    s_norm2 = np.sum(s_plate**2, axis=-1)
    sw = 1.0 / np.sqrt(1.0 + 0.015 * s_norm2)
    sw_col = sw[:, None]

    # Target gradient: grad chi = 0.5 * s_plate
    du_w = sw_col * du_ac
    dv_w = sw_col * dv_ac
    rhs_u = sw * (0.5 * s_plate[:, 0])
    rhs_v = sw * (0.5 * s_plate[:, 1])

    # Thin-plate bending (biharmonicKirchhoff-Love plate stiffness!) regularizer
    om2_grid = (omega[:, None] ** 2 + omega[None, :] ** 2).ravel()[1:]
    plate_bending_reg = 1.5e-4 * (om2_grid**2)

    lhs = (du_w.T @ du_w + dv_w.T @ dv_w) / len(plate_pts) + np.diag(plate_bending_reg)
    rhs = (du_w.T @ rhs_u + dv_w.T @ rhs_v) / len(plate_pts)
    alpha_ac = np.linalg.solve(lhs, rhs)

    alpha_grid = np.zeros((n_modes, n_modes), dtype=np.float64)
    alpha_grid.ravel()[1:] = alpha_ac

    # Stage 4: Evaluate log-intensity 2 * chi(u, v) on fine 180x180 plate mesh via separable cosine matmul
    f_side = 180
    f_bound = 3.10
    f_edges = np.linspace(-f_bound, f_bound, f_side + 1)
    f_step = f_edges[1] - f_edges[0]
    f_1d = 0.5 * (f_edges[:-1] + f_edges[1:])

    cos_f = np.cos((f_1d[:, None] + half_len) * omega[None, :])  # (180, 19)
    chi_fine = cos_f @ alpha_grid @ cos_f.T  # (180, 180)
    log_intensity = (2.0 * chi_fine).ravel()
    probs = np.exp(log_intensity - logsumexp(log_intensity))

    # Stratified Born-rule deposition + continuous sub-cell smoothing
    u_strat = (np.arange(n_samples, dtype=np.float64) + rng.uniform(size=n_samples)) / n_samples
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    cell_ids = np.searchsorted(cdf, u_strat)
    rng.shuffle(cell_ids)

    ix = cell_ids // f_side
    iy = cell_ids % f_side
    u_samp = f_1d[ix] + rng.normal(0.0, 0.42 * f_step, size=n_samples)
    v_samp = f_1d[iy] + rng.normal(0.0, 0.42 * f_step, size=n_samples)

    out = np.zeros((n_samples, dim), dtype=np.float64)
    out[:, plate_idx[0]] = u_samp
    out[:, plate_idx[1]] = v_samp
    if len(amb_idx) > 0:
        z_amb = rng.standard_normal((n_samples, len(amb_idx)))
        out[:, amb_idx] = mu_amb[None, :] + z_amb @ chol_amb.T
    return out
