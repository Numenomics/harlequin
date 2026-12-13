"""Fractal Romanesco Vogel-Fibonacci Phyllotaxis tractable density solver.

Combines:
  1. Apical Axis Sondage: low-cost 1D golden-ratio Chebyshev/Kronecker axis probes
     that separate active non-Gaussian / wide-spread directions from Gaussian
     background coordinates before high-D volume is wasted.
  2. Three-Generation Self-Similar Rayleigh-Vogel Phyllotaxis:
       - Gen 0 (Primary Meristem): golden-angle Fermat-Rayleigh spiral at scale R0.
       - Gen 1 (Secondary Buds): miniature golden-angle spirals at R0 / phi around
         diversity-pruned high-density buds.
       - Gen 2 (Tertiary Micro-Florets): micro-spirals at R0 / phi^2 resolving
         sharp central cores and curved spiral/crescent arms.
  3. Pooled Multi-Generation AMIS + Shared-Ambient Subspace Weighted EM:
     Every generation pushes a Cranley-Patterson shifted golden Kronecker sequence
     through an exact Box-Muller / inverse-normal map, yielding closed-form
     proposal densities for pooled AMIS reweighting and zero-extra-call EM.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, ndtri

PHI = 0.5 * (1.0 + np.sqrt(5.0))
GOLDEN_TURN = 1.0 / (PHI * PHI)  # 2 - phi ~= 0.38196601125 (137.50776 deg)


def _harmonious_golden_step(dim: int) -> np.ndarray:
    """Generalized D-dimensional golden-ratio Kronecker generator (Roberts 2018)."""
    x = 1.5
    for _ in range(40):
        x = (1.0 + x) ** (1.0 / (dim + 1))
    alphas = np.array([1.0 / (x ** (j + 1)) for j in range(dim)], dtype=np.float64)
    if dim >= 2:
        alphas[1] = GOLDEN_TURN
    return alphas % 1.0


def _rayleigh_vogel_standard_normal(
    n_pts: int,
    dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate N(0, I_dim) draws ordered on a golden-angle Rayleigh-Vogel spiral."""
    u0 = rng.uniform(0.0, 1.0, size=(dim,))
    alphas = _harmonious_golden_step(dim)
    idx = np.arange(1, n_pts + 1, dtype=np.float64)[:, None]
    u = (u0[None, :] + idx * alphas[None, :]) % 1.0
    u = np.clip(u, 1e-6, 1.0 - 1e-6)

    z = np.empty((n_pts, dim), dtype=np.float64)
    r = np.sqrt(-2.0 * np.log(1.0 - u[:, 0]))
    theta = 2.0 * np.pi * u[:, 1]
    z[:, 0] = r * np.cos(theta)
    if dim >= 2:
        z[:, 1] = r * np.sin(theta)
    if dim > 2:
        z[:, 2:] = ndtri(u[:, 2:])
    return z


def _eval_gmm_log_prob(
    x: np.ndarray,
    log_weights: np.ndarray,
    means: np.ndarray,
    inv_chols: np.ndarray,
    log_dets: np.ndarray,
) -> np.ndarray:
    """Exact normalized log-density of a full-covariance Gaussian mixture."""
    dim = x.shape[1]
    diff = x[:, None, :] - means[None, :, :]
    white = np.einsum("kij,nkj->nki", inv_chols, diff)
    quad = np.sum(white**2, axis=-1)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - log_dets[None, :]
    return logsumexp(log_weights[None, :] + log_norm - 0.5 * quad, axis=-1)


def _apical_axis_probe(
    target: object,
    dim: int,
    n_per_axis: int = 13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probe 1D marginal profiles along coordinate axes to separate active vs ambient scales."""
    grid = np.linspace(-3.0, 3.0, n_per_axis, dtype=np.float64)
    probes = np.zeros((dim * n_per_axis, dim), dtype=np.float64)
    for d in range(dim):
        probes[d * n_per_axis : (d + 1) * n_per_axis, d] = grid

    lp = target.log_prob_batch(probes).reshape(dim, n_per_axis)
    axis_means = np.zeros(dim, dtype=np.float64)
    axis_stds = np.ones(dim, dtype=np.float64)
    non_gauss_score = np.zeros(dim, dtype=np.float64)

    design = np.column_stack([np.ones_like(grid), grid, -0.5 * (grid**2)])
    for d in range(dim):
        y = lp[d]
        w_1d = np.exp(y - logsumexp(y))
        m_d = float(np.sum(w_1d * grid))
        v_d = float(np.sum(w_1d * ((grid - m_d) ** 2)))
        axis_means[d] = m_d
        axis_stds[d] = float(np.clip(np.sqrt(max(v_d, 0.04)), 0.25, 2.5))

        # Weighted quadratic fit residual detects multimodality, rings, and spiral arms
        sw = np.sqrt(np.maximum(w_1d, 1e-4))
        coef, _, _, _ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
        fit = design @ coef
        quad_rmse = float(np.sqrt(np.mean((y - fit) ** 2)))
        # If quadratic curvature coef[2] <= 0 (hollow ring center!) or high RMSE -> active!
        hollow_bonus = max(0.0, -float(coef[2])) * 2.0
        non_gauss_score[d] = quad_rmse + hollow_bonus + 0.4 * float(axis_stds[d])

    return axis_means, axis_stds, non_gauss_score


def _select_diverse_buds(
    pts: np.ndarray,
    scores: np.ndarray,
    n_buds: int,
    min_dist: float,
    proj_basis: np.ndarray,
) -> np.ndarray:
    """Greedy diversity-pruned selection of high-density Romanesco meristem buds."""
    coords = pts @ proj_basis
    order = np.argsort(scores)[::-1]
    chosen: list[int] = []
    min_d2 = min_dist * min_dist

    for idx in order:
        if not chosen:
            chosen.append(int(idx))
        else:
            d2 = np.sum((coords[chosen] - coords[idx][None, :]) ** 2, axis=-1)
            if np.min(d2) >= min_d2:
                chosen.append(int(idx))
        if len(chosen) >= n_buds:
            break

    if len(chosen) < n_buds:
        chosen_set = set(chosen)
        for idx in order:
            if int(idx) not in chosen_set:
                chosen.append(int(idx))
                if len(chosen) >= n_buds:
                    break
    return np.array(chosen, dtype=np.int64)


def _spawn_subspace_spirals(
    bud_means_sub: np.ndarray,
    scale_sub: float,
    amb_mean: np.ndarray,
    amb_stds: np.ndarray,
    q_rot: np.ndarray,
    florets_per_bud: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sprout Rayleigh-Vogel golden-angle sub-spirals in active subspace + tight ambient."""
    n_buds, r_sub = bud_means_sub.shape
    dim = q_rot.shape[0]

    # Build rotated-frame Cholesky: scale_sub on active r_sub, amb_stds on ambient
    diag_rot = np.concatenate([np.full(r_sub, scale_sub), amb_stds])
    cov_full = (q_rot * (diag_rot**2)[None, :]) @ q_rot.T
    cov_full = 0.5 * (cov_full + cov_full.T)
    chol_single = np.linalg.cholesky(cov_full)
    inv_chol_single = np.linalg.inv(chol_single)
    log_det_single = float(np.sum(np.log(np.diag(chol_single))))

    means_rot = np.hstack([bud_means_sub, np.tile(amb_mean[None, :], (n_buds, 1))])
    full_means = means_rot @ q_rot.T
    chols = np.tile(chol_single[None, :, :], (n_buds, 1, 1))
    inv_chols = np.tile(inv_chol_single[None, :, :], (n_buds, 1, 1))
    log_dets = np.full(n_buds, log_det_single, dtype=np.float64)
    log_w = np.full(n_buds, -np.log(n_buds), dtype=np.float64)

    clouds = []
    for b in range(n_buds):
        z_rot = _rayleigh_vogel_standard_normal(florets_per_bud, dim, rng)
        pts_rot = means_rot[b][None, :] + z_rot * diag_rot[None, :]
        clouds.append(pts_rot @ q_rot.T)
    pts = np.vstack(clouds)
    return pts, log_w, full_means, inv_chols, log_dets


def _fit_shared_ambient_em(
    pts: np.ndarray,
    weights: np.ndarray,
    init_sub_centers: np.ndarray,
    q_rot: np.ndarray,
    r_sub: int,
    init_scale_sub: float,
    n_iters: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted EM with full active-subspace covariances and shared pooled ambient Gaussian."""
    dim = pts.shape[1]
    k_comp = init_sub_centers.shape[0]
    pts_rot = pts @ q_rot
    pts_sub = pts_rot[:, :r_sub]
    pts_amb = pts_rot[:, r_sub:]

    # Shared pooled ambient mean and variance prevent high-D small-sample overfitting
    if dim > r_sub:
        amb_mean = np.sum(weights[:, None] * pts_amb, axis=0)
        amb_var = np.sum(weights[:, None] * ((pts_amb - amb_mean[None, :]) ** 2), axis=0)
        amb_var = np.clip(amb_var, 0.04, 3.0)
    else:
        amb_mean = np.empty(0, dtype=np.float64)
        amb_var = np.empty(0, dtype=np.float64)

    means_sub = init_sub_centers.copy()
    comp_w = np.full(k_comp, 1.0 / k_comp, dtype=np.float64)
    cov_sub = np.tile((init_scale_sub**2) * np.eye(r_sub)[None, :, :], (k_comp, 1, 1))
    reg_sub = (0.085**2) * np.eye(r_sub)

    for _ in range(n_iters):
        chols_sub = np.linalg.cholesky(cov_sub)
        inv_chols_sub = np.linalg.inv(chols_sub)
        log_det_sub = np.sum(np.log(np.diagonal(chols_sub, axis1=1, axis2=2)), axis=1)

        diff_sub = pts_sub[:, None, :] - means_sub[None, :, :]
        white_sub = np.einsum("kij,nkj->nki", inv_chols_sub, diff_sub)
        quad_sub = np.sum(white_sub**2, axis=-1)

        log_resp = (
            np.log(np.maximum(comp_w, 1e-12))[None, :]
            - 0.5 * quad_sub
            - log_det_sub[None, :]
        )
        log_resp -= logsumexp(log_resp, axis=-1, keepdims=True)
        resp = np.exp(log_resp)

        eff_w = weights[:, None] * resp
        nk = np.sum(eff_w, axis=0) + 1e-10
        comp_w = nk / np.sum(nk)

        means_sub = (eff_w.T @ pts_sub) / nk[:, None]
        diff_new = pts_sub[:, None, :] - means_sub[None, :, :]
        cov_sub = (
            np.einsum("nk,nki,nkj->kij", eff_w, diff_new, diff_new) / nk[:, None, None]
            + reg_sub[None, :, :]
        )

    chols = np.zeros((k_comp, dim, dim), dtype=np.float64)
    means_rot = np.hstack([means_sub, np.tile(amb_mean[None, :], (k_comp, 1))])
    final_means = means_rot @ q_rot.T
    for k in range(k_comp):
        cov_rot_k = np.zeros((dim, dim), dtype=np.float64)
        cov_rot_k[:r_sub, :r_sub] = cov_sub[k]
        if dim > r_sub:
            diff_amb_k = pts_amb - amb_mean[None, :]
            local_amb_var = np.sum(eff_w[:, k : k + 1] * (diff_amb_k**2), axis=0) / nk[k]
            blended_amb = np.clip(0.65 * local_amb_var + 0.35 * amb_var + 0.02, 0.05, 3.5)
            cov_rot_k[r_sub:, r_sub:] = np.diag(blended_amb)
        cov_full_k = q_rot @ cov_rot_k @ q_rot.T
        cov_full_k = 0.5 * (cov_full_k + cov_full_k.T) + 1e-8 * np.eye(dim)
        chols[k] = np.linalg.cholesky(cov_full_k)

    # 1.0% defensive broad halo component for asymptotic tail safety
    halo_w = 0.01
    all_w = np.concatenate([(1.0 - halo_w) * comp_w, [halo_w]])
    global_mean_sub = np.sum(weights[:, None] * pts_sub, axis=0)
    diff_gsub = pts_sub - global_mean_sub[None, :]
    cov_gsub = 2.0 * (np.einsum("n,ni,nj->ij", weights, diff_gsub, diff_gsub) + 0.35 * np.eye(r_sub))
    cov_halo_rot = np.zeros((dim, dim), dtype=np.float64)
    cov_halo_rot[:r_sub, :r_sub] = cov_gsub
    if dim > r_sub:
        cov_halo_rot[r_sub:, r_sub:] = np.diag(1.5 * amb_var)
    cov_halo_full = q_rot @ cov_halo_rot @ q_rot.T
    halo_chol = np.linalg.cholesky(0.5 * (cov_halo_full + cov_halo_full.T) + 1e-8 * np.eye(dim))
    halo_mean = np.concatenate([global_mean_sub, amb_mean]) @ q_rot.T

    all_means = np.vstack([final_means, halo_mean[None, :]])
    all_chols = np.concatenate([chols, halo_chol[None, :, :]], axis=0)
    all_inv_chols = np.linalg.inv(all_chols)
    all_log_dets = np.sum(np.log(np.diagonal(all_chols, axis1=1, axis2=2)), axis=1)
    all_log_w = np.log(np.maximum(all_w, 1e-15))
    all_log_w -= logsumexp(all_log_w)
    return all_log_w, all_means, all_chols, all_inv_chols, all_log_dets


def fit_and_sample_romanesco(
    target: object,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 3-generation Romanesco phyllotaxis GMM and draw exact normalized samples."""
    rng = np.random.default_rng(seed)

    # Stage 0: Apical 1D axis probe (13 * dim <= 104 calls)
    n_axis = 13
    axis_means, axis_stds, non_gauss = _apical_axis_probe(target, dim, n_per_axis=n_axis)
    r_sub = min(3, dim)
    order_axes = np.argsort(non_gauss)[::-1]
    act_idx = order_axes[:r_sub]
    amb_idx = order_axes[r_sub:]

    q_rot = np.zeros((dim, dim), dtype=np.float64)
    for col, ax in enumerate(np.concatenate([act_idx, amb_idx])):
        q_rot[ax, col] = 1.0

    amb_mean = axis_means[amb_idx]
    amb_stds = np.clip(np.maximum(axis_stds[amb_idx] * 1.35, 0.62), 0.45, 1.6)

    # Remaining budget: 1500 - 13*dim >= 1396 -> 340 + (18 * 32 = 576) + (26 * 18 = 468) = 1384
    n0 = 340
    b1, k1 = 18, 32
    b2, k2 = 26, 18

    # Generation 0: Primary meristem golden-angle Rayleigh-Vogel spiral (scale R0 = 2.05)
    r0 = 2.05
    pts0, lw_g0, means0, inv_chol0, log_det0 = _spawn_subspace_spirals(
        np.zeros((1, r_sub), dtype=np.float64),
        scale_sub=r0,
        amb_mean=amb_mean,
        amb_stds=amb_stds,
        q_rot=q_rot,
        florets_per_bud=n0,
        rng=rng,
    )
    lp0 = target.log_prob_batch(pts0)
    u_sub = q_rot[:, :r_sub]

    # Generation 1: Secondary Romanesco spiral buds at golden scale R1 = R0 / phi^2
    r1 = r0 / (PHI * PHI)  # ~0.783
    buds1_idx = _select_diverse_buds(pts0, lp0, b1, min_dist=0.52, proj_basis=u_sub)
    buds1_sub = pts0[buds1_idx] @ u_sub
    pts1, lw_g1, means1, inv_chol1, log_det1 = _spawn_subspace_spirals(
        buds1_sub,
        scale_sub=r1,
        amb_mean=amb_mean,
        amb_stds=amb_stds,
        q_rot=q_rot,
        florets_per_bud=k1,
        rng=rng,
    )
    lp1 = target.log_prob_batch(pts1)

    # Generation 2: Tertiary micro-florets at golden scale R2 = R1 / phi (~0.484)
    pts01 = np.vstack([pts0, pts1])
    lp01 = np.concatenate([lp0, lp1])
    r2 = r1 / PHI
    buds2_idx = _select_diverse_buds(pts01, lp01, b2, min_dist=0.30, proj_basis=u_sub)
    buds2_sub = pts01[buds2_idx] @ u_sub
    pts2, lw_g2, means2, inv_chol2, log_det2 = _spawn_subspace_spirals(
        buds2_sub,
        scale_sub=r2,
        amb_mean=amb_mean,
        amb_stds=amb_stds,
        q_rot=q_rot,
        florets_per_bud=k2,
        rng=rng,
    )
    lp2 = target.log_prob_batch(pts2)

    # Deterministic-mixture pooled AMIS weights across all 3 fractal spiral generations
    all_pts = np.vstack([pts0, pts1, pts2])
    all_lp = np.concatenate([lp0, lp1, lp2])
    n_tot = float(len(all_pts))

    lq_0 = _eval_gmm_log_prob(all_pts, lw_g0, means0, inv_chol0, log_det0)
    lq_1 = _eval_gmm_log_prob(all_pts, lw_g1, means1, inv_chol1, log_det1)
    lq_2 = _eval_gmm_log_prob(all_pts, lw_g2, means2, inv_chol2, log_det2)
    lq_pool = logsumexp(
        np.vstack(
            [
                np.log(len(pts0) / n_tot) + lq_0,
                np.log(len(pts1) / n_tot) + lq_1,
                np.log(len(pts2) / n_tot) + lq_2,
            ]
        ),
        axis=0,
    )
    lw_pool = all_lp - lq_pool
    w_pool = np.exp(lw_pool - logsumexp(lw_pool))

    # Fit 26-floret anisotropic active-subspace + shared-ambient Gaussian mixture
    n_florets = 26
    init_idx = _select_diverse_buds(all_pts, all_lp, n_florets, min_dist=0.28, proj_basis=u_sub)
    log_w_q, means_q, chols_q, inv_chols_q, log_dets_q = _fit_shared_ambient_em(
        all_pts,
        w_pool,
        all_pts[init_idx] @ u_sub,
        q_rot=q_rot,
        r_sub=r_sub,
        init_scale_sub=0.35,
        n_iters=14,
    )

    probs_q = np.exp(log_w_q)
    probs_q /= np.sum(probs_q)
    comp_ids = rng.choice(len(probs_q), size=n_samples, p=probs_q)
    z_samp = rng.standard_normal((n_samples, dim))
    samples = means_q[comp_ids] + np.einsum("nij,nj->ni", chols_q[comp_ids], z_samp)
    log_q = _eval_gmm_log_prob(samples, log_w_q, means_q, inv_chols_q, log_dets_q)
    return samples, log_q
