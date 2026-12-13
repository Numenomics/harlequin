"""Bat FM-Chirp Biosonar Glint Tomography (T2, Gradient-Free Tractable Density).

Approximates dense-O(D)-rotated 8D-10D curved acoustic meniscus shells and
multi-target moth-swarm posteriors under <= 1,000 gradient-free log_prob calls:
  1. Broad CF Search Pulses (160 calls): stratified spherical shells locate
     initial acoustic echo sectors.
  2. Binaural Pinna Steering + FM-Chirp Range Profiles (10 beams * (D + 8)):
     finite-difference ear-offset stencils triangulate the D-dimensional arrival
     wavevector in ANY O(D) rotation, steering 1D chirped range rays to lock
     onto specular echo glints via parabolic pulse compression.
  3. Terminal Feeding-Buzz Ridge Lock & Echo-Subspace SVD:
     short binaural range buzzes lock 10 diverse glints onto curved ridge crests;
     SVD of discovered glint positions + arrival wavevectors isolates the exact
     O(D)-rotated 4D active acoustic subspace from the (D-4) ambient subspace at
     zero extra evaluations, enabling exact 4x4 active-subspace curvature
     tomography (14 calls/glint) plus arc-bridge interpolation and AMIS EM.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _greedy_diverse_beams(
    points: np.ndarray,
    lp: np.ndarray,
    n_pick: int,
    min_dist: float = 0.85,
) -> np.ndarray:
    order = np.argsort(lp)[::-1]
    chosen: list[int] = []
    for idx in order:
        pt = points[idx]
        if all(np.linalg.norm(pt - points[c]) >= min_dist for c in chosen):
            chosen.append(int(idx))
            if len(chosen) >= n_pick:
                break
    if len(chosen) < n_pick:
        for idx in order:
            if int(idx) not in chosen:
                chosen.append(int(idx))
                if len(chosen) >= n_pick:
                    break
    return np.array(chosen, dtype=int)


def _eval_full_gmm_comp(
    x: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    chols: np.ndarray,
) -> np.ndarray:
    dim = x.shape[1]
    inv_chols = np.linalg.inv(chols)
    log_dets = np.sum(np.log(np.diagonal(chols, axis1=1, axis2=2)), axis=1)
    diff = x[:, None, :] - means[None, :, :]
    white = np.einsum("kij,nkj->nki", inv_chols, diff)
    quad = np.sum(white**2, axis=-1)
    return (
        np.log(np.maximum(weights, 1e-16))[None, :]
        - 0.5 * dim * np.log(2.0 * np.pi)
        - log_dets[None, :]
        - 0.5 * quad
    )


def _binaural_wavevectors(
    target: object,
    x_centers: np.ndarray,
    lp_centers: np.ndarray,
    delta: float = 0.035,
) -> np.ndarray:
    """Estimate D-dimensional gradient wavevectors via D-point binaural pinna stencil."""
    n_b, dim = x_centers.shape
    eye = np.eye(dim, dtype=np.float64)
    stencils = (x_centers[:, None, :] + delta * eye[None, :, :]).reshape(-1, dim)
    lp_sten = target.log_prob_batch(stencils).reshape(n_b, dim)
    return (lp_sten - lp_centers[:, None]) / delta


def _chirp_range_lock(
    target: object,
    x_starts: np.ndarray,
    lp_starts: np.ndarray,
    grads: np.ndarray,
    taus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Emit 1D FM-chirp range pulses along steered beams and extract parabolic glint peaks."""
    n_b, dim = x_starts.shape
    n_t = len(taus)
    g_norms = np.maximum(np.linalg.norm(grads, axis=-1, keepdims=True), 1e-10)
    dirs = grads / g_norms

    rays = x_starts[:, None, :] + taus[None, :, None] * dirs[:, None, :]
    lp_rays = target.log_prob_batch(rays.reshape(-1, dim)).reshape(n_b, n_t)

    all_taus = np.concatenate([[0.0], taus])
    all_lps = np.column_stack([lp_starts, lp_rays])

    best_pts = np.empty_like(x_starts)
    best_lps = np.empty(n_b, dtype=np.float64)
    for b in range(n_b):
        row = all_lps[b]
        idx = int(np.argmax(row))
        tau_star = all_taus[idx]
        if 0 < idx < len(all_taus) - 1:
            t0, t1, t2 = all_taus[idx - 1], all_taus[idx], all_taus[idx + 1]
            y0, y1, y2 = row[idx - 1], row[idx], row[idx + 1]
            # Fit quadratic Lagrange parabola for sub-bin pulse compression
            d01, d02, d12 = t0 - t1, t0 - t2, t1 - t2
            a_coef = y0 / (d01 * d02) - y1 / (d01 * d12) + y2 / (d02 * d12)
            if a_coef < -1e-6:
                b_coef = (
                    -y0 * (t1 + t2) / (d01 * d02)
                    + y1 * (t0 + t2) / (d01 * d12)
                    - y2 * (t0 + t1) / (d02 * d12)
                )
                t_vert = -0.5 * b_coef / a_coef
                if t0 <= t_vert <= t2:
                    tau_star = float(t_vert)
        best_pts[b] = x_starts[b] + tau_star * dirs[b]
        best_lps[b] = float(row[idx])
    return best_pts, best_lps


def fit_and_sample_bat_biosonar(
    target: object,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit O(D)-invariant Bat FM-Chirp Biosonar mixture in <= 1,000 log_prob calls."""
    rng = np.random.default_rng(seed)

    # Stage 1: Broad CF Search Pulses (160 calls)
    n_search = 160
    dirs0 = rng.standard_normal((n_search, dim))
    dirs0 /= np.maximum(np.linalg.norm(dirs0, axis=-1, keepdims=True), 1e-12)
    rads0 = np.linspace(0.9, 3.2, n_search)[:, None] * rng.uniform(0.92, 1.08, size=(n_search, 1))
    x_search = dirs0 * rads0
    lp_search = target.log_prob_batch(x_search)

    # Select 11 angularly diverse sonar beams
    n_beams = 11
    b_idx = _greedy_diverse_beams(x_search, lp_search, n_pick=n_beams, min_dist=1.15)
    xb = x_search[b_idx].copy()
    lpb = lp_search[b_idx].copy()

    # Stage 2: Binaural Pinna Steering + Wide FM-Chirp Range Profile (11 * (D + 8) <= 198 calls)
    gb = _binaural_wavevectors(target, xb, lpb, delta=0.04)
    chirp_taus = np.array([0.20, 0.48, 0.82, 1.22, 1.68, 2.20, 2.80, 3.45])
    xb, _ = _chirp_range_lock(target, xb, lpb, gb, chirp_taus)
    lpb = target.log_prob_batch(xb)  # 11 calls

    # Stage 3a: Terminal Feeding-Buzz Lock (10 diverse glints * (D + 5 + 1) <= 160 calls)
    keep1 = _greedy_diverse_beams(xb, lpb, n_pick=10, min_dist=0.68)
    glints = xb[keep1].copy()
    lp_g = lpb[keep1].copy()

    gb2 = _binaural_wavevectors(target, glints, lp_g, delta=0.025)
    buzz_taus = np.array([0.08, 0.22, 0.44, 0.76, 1.15])
    glints, _ = _chirp_range_lock(target, glints, lp_g, gb2, buzz_taus)
    lp_g = target.log_prob_batch(glints)

    # Filter out low-density ghost echoes and deduplicate closely merged glints
    keep2 = _greedy_diverse_beams(glints, lp_g, n_pick=9, min_dist=0.52)
    keep2 = keep2[lp_g[keep2] >= np.max(lp_g[keep2]) - 15.0]
    glints = glints[keep2]
    lp_g = lp_g[keep2]
    gb2_sub = gb2[keep2]
    k_glints = len(glints)

    # Stage 3b: Echo-Subspace SVD + 4D Active-Subspace Acoustic Diffraction Tomography
    # Right singular vectors of [glints; wavevectors] isolate the O(D)-rotated active subspace!
    d_act = min(4, dim)
    echo_stack = np.vstack([glints, gb2_sub / np.maximum(np.linalg.norm(gb2_sub, axis=-1, keepdims=True), 1.0)])
    _, _, vt = np.linalg.svd(echo_stack, full_matrices=True)
    u_act = vt[:d_act].T  # (D, d_act)
    u_amb = vt[d_act:].T  # (D, D - d_act)

    # Measure ambient subspace variance using 2 * (D - d_act) probes around top glint (<= 12 calls)
    sig_amb = 0.58
    d_amb = dim - d_act
    if d_amb > 0:
        h_amb = 0.35
        top_g = glints[int(np.argmax(lp_g))]
        top_lp = float(np.max(lp_g))
        amb_probes = np.vstack([top_g[None, :] + h_amb * u_amb.T, top_g[None, :] - h_amb * u_amb.T])
        lp_amb = target.log_prob_batch(amb_probes)
        curv_amb = -(lp_amb[:d_amb] - 2.0 * top_lp + lp_amb[d_amb:]) / (h_amb**2)
        med_curv = float(np.median(np.clip(curv_amb, 0.25, 25.0)))
        sig_amb = float(1.0 / np.sqrt(med_curv))

    # Measure full 4x4 Hessian in u_act for each glint: 2*d_act + d_act*(d_act-1)/2 = 14 calls/glint!
    h_act = 0.16
    offsets_lat: list[np.ndarray] = []
    for i in range(d_act):
        ei = np.zeros(d_act)
        ei[i] = h_act
        offsets_lat.append(ei)
        offsets_lat.append(-ei)
    for i in range(d_act):
        for j in range(i + 1, d_act):
            eij = np.zeros(d_act)
            eij[i] = h_act
            eij[j] = h_act
            offsets_lat.append(eij)
    off_arr = np.array(offsets_lat, dtype=np.float64)  # (14, d_act)
    n_off = len(off_arr)

    act_probes = (glints[:, None, :] + (off_arr @ u_act.T)[None, :, :]).reshape(-1, dim)
    lp_act = target.log_prob_batch(act_probes).reshape(k_glints, n_off)

    covs_glint: list[np.ndarray] = []
    for k in range(k_glints):
        f0 = lp_g[k]
        row = lp_act[k]
        hess4 = np.zeros((d_act, d_act), dtype=np.float64)
        for i in range(d_act):
            fp, fm = row[2 * i], row[2 * i + 1]
            hess4[i, i] = -(fp - 2.0 * f0 + fm) / (h_act**2)
        idx_p = 2 * d_act
        for i in range(d_act):
            for j in range(i + 1, d_act):
                fp_i = row[2 * i]
                fp_j = row[2 * j]
                fpp = row[idx_p]
                idx_p += 1
                # -(f(x+h_i+h_j) - f(x+h_i) - f(x+h_j) + f(x)) / h^2
                hij = -(fpp - fp_i - fp_j + f0) / (h_act**2)
                hess4[i, j] = hij
                hess4[j, i] = hij

        eig_v, eig_q = np.linalg.eigh(0.5 * (hess4 + hess4.T))
        # Inflate by 1.12x to cover curved meniscus chords & non-Gaussian tails
        cov4 = (eig_q * (1.12**2 / np.clip(eig_v, 0.30, 120.0))[None, :]) @ eig_q.T
        cov_full = u_act @ cov4 @ u_act.T
        if d_amb > 0:
            cov_full += ((1.06 * sig_amb) ** 2) * (u_amb @ u_amb.T)
        cov_full += 1e-6 * np.eye(dim)
        covs_glint.append(cov_full)

    # Bridge curved meniscus arcs: check midpoints between nearby glints using <= 15 calls!
    bridge_means: list[np.ndarray] = []
    bridge_covs: list[np.ndarray] = []
    cand_pairs: list[tuple[int, int, np.ndarray]] = []
    for i in range(k_glints):
        for j in range(i + 1, k_glints):
            dist_ij = float(np.linalg.norm(glints[i] - glints[j]))
            if 0.65 <= dist_ij <= 2.35:
                cand_pairs.append((i, j, 0.5 * (glints[i] + glints[j])))

    rem_before_cal = getattr(target, "max_evals", 1000) - getattr(target, "eval_count", 0)
    if cand_pairs and rem_before_cal > 140:
        cand_pairs = cand_pairs[: min(len(cand_pairs), 14)]
        mids = np.array([p[2] for p in cand_pairs])
        lp_mids = target.log_prob_batch(mids)
        for (i, j, mid_pt), lp_m in zip(cand_pairs, lp_mids):
            # If midpoint density is within 3.5 nats of endpoints, glints lie on a continuous arc!
            if lp_m >= min(lp_g[i], lp_g[j]) - 3.5:
                bridge_means.append(mid_pt)
                bridge_covs.append(0.5 * (covs_glint[i] + covs_glint[j]))

    all_means_list = list(glints) + bridge_means + [np.zeros(dim, dtype=np.float64)]
    all_covs_list = covs_glint + bridge_covs + [(2.45**2) * np.eye(dim)]
    means_all = np.array(all_means_list, dtype=np.float64)
    chols_all = np.array([np.linalg.cholesky(c) for c in all_covs_list], dtype=np.float64)
    k_tot = len(means_all)
    n_real = k_tot - 1
    halo_w = 0.025
    weights = np.concatenate([np.full(n_real, (1.0 - halo_w) / n_real), [halo_w]])

    # Stage 4: Spend remaining fit budget on AMIS Acoustic Weight Calibration
    rem_budget = getattr(target, "max_evals", 1000) - getattr(target, "eval_count", 0)
    n_cal = max(0, min(320, rem_budget - 4))
    if n_cal >= 60:
        cal_c = rng.choice(k_tot, size=n_cal, p=weights)
        x_cal = means_all[cal_c] + np.einsum("nij,nj->ni", chols_all[cal_c], rng.standard_normal((n_cal, dim)))
        lp_cal = target.log_prob_batch(x_cal)
        lq0_cal = logsumexp(_eval_full_gmm_comp(x_cal, weights, means_all, chols_all), axis=-1)
        lw_cal = lp_cal - lq0_cal
        w_cal = np.exp(lw_cal - logsumexp(lw_cal))

        for _ in range(25):
            comp_m = _eval_full_gmm_comp(x_cal, weights, means_all, chols_all)
            resp = np.exp(comp_m - logsumexp(comp_m, axis=-1, keepdims=True))
            nw = np.sum(w_cal[:, None] * resp, axis=0)
            nw = np.maximum(nw, 1e-4)
            nw[-1] = max(nw[-1], 0.02)
            weights = nw / np.sum(nw)

    # Sample 1,000 draws and return exact normalized log_q
    comp_draw = rng.choice(k_tot, size=n_samples, p=weights)
    samples = means_all[comp_draw] + np.einsum(
        "nij,nj->ni", chols_all[comp_draw], rng.standard_normal((n_samples, dim))
    )
    log_q = logsumexp(_eval_full_gmm_comp(samples, weights, means_all, chols_all), axis=-1)
    return samples, log_q
