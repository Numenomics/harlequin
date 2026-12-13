"""Magic-Angle Twisted Bilayer Moiré Spectral Demodulator (T4, Implicit Generator).

Recovers high-contrast multi-wavevector corrugated interference posteriors
(25 to 45 separated optical-lattice dimples in 4D-6D) under <= 900 gradient-free
log_prob evaluations:
  1. Bilayer Moiré Grating Probes:
     - Layer 1: 1D axial crystal lines t * e_d resolve per-axis carrier curvature
       and candidate projected spatial frequencies |k_{m,d}|.
     - Layer 2: Conjugate magic-angle twisted shear lines t * (e_0 +/- alpha * e_d)
       (and t * (e_1 - beta * e_d)) lie strictly inside 2D coordinate planes
       (killing all other coordinates x_j = 0) while creating Moiré sum/difference
       beat frequencies k_{m,0} +/- alpha * k_{m,d} that break sign and mode-pairing
       degeneracy.
     - Layer 3: Broad random-phase 3D-6D probes anchor off-diagonal envelope covariance.
  2. Sequential Wavevector Peeling + Joint Interferometric Phase-Lock:
     Peels dominant wavevectors one by one via 2D Moiré plane correlation + full-space
     nonlinear least-squares refinement, then jointly polishes the quadratic envelope
     and all wavevectors to machine precision before exact envelope rejection sampling.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def _build_quad_features(x: np.ndarray) -> np.ndarray:
    """Design matrix [1, x_0..x_{D-1}, x_0^2..x_{D-1}^2, x_i*x_j (i<j)]."""
    n, dim = x.shape
    cols = [np.ones((n, 1), dtype=np.float64), x, -0.5 * (x**2)]
    cross = []
    for i in range(dim):
        for j in range(i + 1, dim):
            cross.append((-x[:, i] * x[:, j])[:, None])
    if cross:
        cols.append(np.hstack(cross))
    return np.hstack(cols)


def _unpack_quad_params(beta: np.ndarray, dim: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Extract (c0, b_vec, prec_mat) where Q(x) = c0 + b^T x - 0.5 * x^T prec x."""
    c0 = float(beta[0])
    b_vec = beta[1 : 1 + dim].copy()
    diag_p = beta[1 + dim : 1 + 2 * dim]
    prec = np.diag(diag_p)
    idx = 1 + 2 * dim
    for i in range(dim):
        for j in range(i + 1, dim):
            prec[i, j] = prec[j, i] = beta[idx]
            idx += 1
    return c0, b_vec, prec


def _scan_1d_freq(t: np.ndarray, r: np.ndarray, freqs: np.ndarray) -> tuple[float, float]:
    """Return (best_freq, best_amp) of residual r(t) after removing [1, t, t^2]."""
    basis_poly = np.column_stack([np.ones_like(t), t, t**2])
    q_poly, _ = np.linalg.qr(basis_poly)
    r_clean = r - q_poly @ (q_poly.T @ r)

    best_f = float(freqs[0])
    best_e = -1.0
    best_amp = 0.0
    phases = np.outer(t, freqs)  # (N, F)
    cos_m = np.cos(phases)
    sin_m = np.sin(phases)
    for idx in range(len(freqs)):
        ab = np.column_stack([cos_m[:, idx], sin_m[:, idx]])
        coef, _, _, _ = np.linalg.lstsq(ab, r_clean, rcond=None)
        fit = ab @ coef
        energy = float(np.dot(fit, fit))
        if energy > best_e:
            best_e = energy
            best_f = float(freqs[idx])
            best_amp = float(np.hypot(coef[0], coef[1]))
    return best_f, best_amp


def generate_moire_samples(
    target: object,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Demodulate Moire superlattice posterior in <= 900 log_prob calls and draw exact samples."""
    rng = np.random.default_rng(seed)

    # Stage 1: Construct Bilayer Moire Sampling Grating (<= 865 calls for D <= 6)
    probe_blocks: list[np.ndarray] = []

    # Layer 1: Axial gratings (49 points per axis)
    n_ax = 49
    t_ax = np.linspace(-2.9, 2.9, n_ax)
    ax_slices: list[tuple[int, int]] = []
    cursor = 0
    for d in range(dim):
        pts = np.zeros((n_ax, dim), dtype=np.float64)
        pts[:, d] = t_ax
        probe_blocks.append(pts)
        ax_slices.append((cursor, cursor + n_ax))
        cursor += n_ax

    # Layer 2: Conjugate Magic-Angle Twisted Bilayer lines t * (e_0 +/- alpha * e_d)
    alpha = 0.63707  # tan(32.5 deg) irrational-aspect Moire twist
    n_tw = 23
    t_tw = np.linspace(-2.35, 2.35, n_tw)
    for d in range(1, dim):
        for sgn in (1.0, -1.0):
            pts = np.zeros((n_tw, dim), dtype=np.float64)
            pts[:, 0] = t_tw
            pts[:, d] = sgn * alpha * t_tw
            probe_blocks.append(pts)
            cursor += n_tw

    # Secondary anchor twist lines t * (e_1 + beta * e_d) for d >= 2 (handles k_{m,0} == 0)
    beta_tw = -0.57735
    n_tw2 = 19
    t_tw2 = np.linspace(-2.2, 2.2, n_tw2)
    for d in range(2, dim):
        pts = np.zeros((n_tw2, dim), dtype=np.float64)
        pts[:, 1] = t_tw2
        pts[:, d] = beta_tw * t_tw2
        probe_blocks.append(pts)
        cursor += n_tw2

    # Layer 3: Broad random-phase 3D-6D macro-envelope probes using remaining budget
    max_budget = int(getattr(target, "max_evals", 900))
    n_rand = max(120, max_budget - cursor - 15)
    probe_blocks.append(rng.normal(0.0, 1.40, size=(n_rand, dim)))

    x_all = np.vstack(probe_blocks)
    y_all = target.log_prob_batch(x_all)

    # Stage 2: Initial Smooth Quadratic Envelope Separation
    phi_q = _build_quad_features(x_all)
    beta_q, _, _, _ = np.linalg.lstsq(phi_q, y_all, rcond=None)
    residual = y_all - phi_q @ beta_q

    # Stage 3: Sequential Bilayer Moire Wavevector Peeling
    freqs_1d = np.linspace(0.40, 4.80, 360)
    grid_kd = np.linspace(-4.80, 4.80, 385)
    found_k: list[np.ndarray] = []

    for _ in range(4):
        # Find strongest remaining oscillatory axis
        best_anchor = 0
        best_freq_a = 0.0
        best_amp_a = 0.0
        for d in range(dim):
            sl0, sl1 = ax_slices[d]
            f_d, amp_d = _scan_1d_freq(t_ax, residual[sl0:sl1], freqs_1d)
            if amp_d > best_amp_a:
                best_amp_a = amp_d
                best_freq_a = f_d
                best_anchor = d

        if best_amp_a < 0.12:
            break

        k_init = np.zeros(dim, dtype=np.float64)
        k_init[best_anchor] = best_freq_a

        # Resolve every other coordinate k_d on the clean 2D plane where x_j == 0 for j not in {anchor, d}!
        for d in range(dim):
            if d == best_anchor:
                continue
            other_axes = [j for j in range(dim) if j not in (best_anchor, d)]
            in_plane = np.all(np.abs(x_all[:, other_axes]) < 1e-12, axis=1)
            xp = x_all[in_plane]
            rp = residual[in_plane]
            if len(xp) < 25:
                continue

            phase_a = k_init[best_anchor] * xp[:, best_anchor]
            cand_phases = phase_a[:, None] + np.outer(xp[:, d], grid_kd)
            cos_g = np.cos(cand_phases)
            sin_g = np.sin(cand_phases)

            best_kd = 0.0
            best_score = -1.0
            for g_idx in range(len(grid_kd)):
                ab = np.column_stack([cos_g[:, g_idx], sin_g[:, g_idx]])
                coef, _, _, _ = np.linalg.lstsq(ab, rp, rcond=None)
                fit = ab @ coef
                sc = float(np.dot(fit, fit))
                if sc > best_score:
                    best_score = sc
                    best_kd = float(grid_kd[g_idx])
            if abs(best_kd) < 0.12:
                best_kd = 0.0
            k_init[d] = best_kd

        # Full-space D-dimensional wavevector & phase lock on all ~885 points
        def _single_mode_res(params: np.ndarray) -> np.ndarray:
            kv = params[:dim]
            uc, vs = params[dim], params[dim + 1]
            ang = x_all @ kv
            return residual - (uc * np.cos(ang) + vs * np.sin(ang))

        ang0 = x_all @ k_init
        ab0 = np.column_stack([np.cos(ang0), np.sin(ang0)])
        uv0, _, _, _ = np.linalg.lstsq(ab0, residual, rcond=None)
        p0 = np.concatenate([k_init, uv0])
        ls_single = least_squares(_single_mode_res, p0, method="trf", max_nfev=80)
        k_ref = ls_single.x[:dim]
        amp_ref = float(np.hypot(ls_single.x[dim], ls_single.x[dim + 1]))
        if amp_ref < 0.10:
            break

        found_k.append(k_ref)

        # Jointly refit quadratic envelope + all discovered wavevectors so far
        m_cur = len(found_k)

        def _joint_res(theta_p: np.ndarray, n_m: int = m_cur) -> np.ndarray:
            n_q = phi_q.shape[1]
            bq = theta_p[:n_q]
            pred = phi_q @ bq
            offset = n_q
            for m_i in range(n_m):
                km = theta_p[offset : offset + dim]
                um, vm = theta_p[offset + dim], theta_p[offset + dim + 1]
                ang = x_all @ km
                pred = pred + um * np.cos(ang) + vm * np.sin(ang)
                offset += dim + 2
            return y_all - pred

        # Initialize linear parameters [beta_q, (u_m, v_m)] by exact linear lstsq at current k_vecs
        trig_cols = [phi_q]
        for km in found_k:
            ang = x_all @ km
            trig_cols.append(np.column_stack([np.cos(ang), np.sin(ang)]))
        lin_mat = np.hstack(trig_cols)
        lin_sol, _, _, _ = np.linalg.lstsq(lin_mat, y_all, rcond=None)

        n_q = phi_q.shape[1]
        init_joint = [lin_sol[:n_q]]
        for m_i, km in enumerate(found_k):
            uv_m = lin_sol[n_q + 2 * m_i : n_q + 2 * m_i + 2]
            init_joint.append(np.concatenate([km, uv_m]))
        p_joint0 = np.concatenate(init_joint)

        ls_joint = least_squares(_joint_res, p_joint0, method="trf", max_nfev=120)
        p_opt = ls_joint.x
        beta_q = p_opt[:n_q]
        found_k = []
        offset = n_q
        for _m_i in range(m_cur):
            found_k.append(p_opt[offset : offset + dim].copy())
            offset += dim + 2
        residual = _joint_res(p_opt)
        if float(np.sqrt(np.mean(residual**2))) < 1e-3:
            break

    # Unpack final demodulated envelope & wavevectors
    _, b_hat, prec_hat = _unpack_quad_params(beta_q, dim)
    sym_prec = 0.5 * (prec_hat + prec_hat.T)
    eig_v, eig_q = np.linalg.eigh(sym_prec)
    eig_v_safe = np.clip(eig_v, 0.15, 50.0)
    cov_hat = (eig_q * (1.0 / eig_v_safe)[None, :]) @ eig_q.T
    chol_hat = np.linalg.cholesky(cov_hat)
    mu_hat = cov_hat @ b_hat

    # Recompute exact (u_m, v_m) at converged wavevectors
    trig_cols = [phi_q]
    for km in found_k:
        ang = x_all @ km
        trig_cols.append(np.column_stack([np.cos(ang), np.sin(ang)]))
    lin_sol, _, _, _ = np.linalg.lstsq(np.hstack(trig_cols), y_all, rcond=None)
    n_q = phi_q.shape[1]
    k_arr = np.array(found_k, dtype=np.float64) if found_k else np.zeros((0, dim))
    amps_hat = []
    phases_hat = []
    for m_i in range(len(found_k)):
        um, vm = lin_sol[n_q + 2 * m_i], lin_sol[n_q + 2 * m_i + 1]
        # u cos(k.x) + v sin(k.x) = A cos(k.x + phi) where A = hypot(u,v), phi = atan2(-v, u)
        amps_hat.append(float(np.hypot(um, vm)))
        phases_hat.append(float(np.arctan2(-vm, um)))
    amps_arr = np.array(amps_hat, dtype=np.float64)
    phases_arr = np.array(phases_hat, dtype=np.float64)

    # Stage 4: Exact Surrogate Envelope Rejection Sampling (zero extra target calls!)
    if len(amps_arr) == 0:
        return mu_hat[None, :] + rng.standard_normal((n_samples, dim)) @ chol_hat.T

    amp_bound = float(np.sum(np.abs(amps_arr)))
    accepted: list[np.ndarray] = []
    total = 0
    while total < n_samples:
        batch = 6000
        cand = mu_hat[None, :] + rng.standard_normal((batch, dim)) @ chol_hat.T
        osc = np.sum(amps_arr[None, :] * np.cos(cand @ k_arr.T + phases_arr[None, :]), axis=-1)
        keep = cand[np.log(rng.uniform(size=batch)) < (osc - amp_bound)]
        if len(keep) > 0:
            accepted.append(keep)
            total += len(keep)
    return np.vstack(accepted)[:n_samples]
