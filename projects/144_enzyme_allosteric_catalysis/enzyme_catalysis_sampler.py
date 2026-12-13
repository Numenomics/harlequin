"""Enzymatic Induced-Fit & Allosteric Transition-State Catalysis MCMC (T2).

Solves shape-mismatched multimodal sampling (orthogonal 8.5:1 cigars paired
with curved non-Gaussian banana wells behind > 20-nat barriers) while preserving
exact T2 target invariance:
  1. Frozen Active-Site Warmup (<= 3,000 evals, frozen permanently before sampling):
     Multi-start damped score ascent locates wells; short local exploratory chains
     capture full pocket geometry (including curved banana spread) as conformation
     factors {mu_k, L_k}; importance calibration estimates relative free energies
     and freezes a Transition-State Saddle-Bridge Holo potential q_enz(theta).
  2. Coupled Apo-Holo Allosteric Cycle + Induced-Fit Conformational Isomerization:
     - Apo chains (lambda = 0) target the exact unmodified posterior log p(theta).
     - Holo chains (lambda = 0.72) target the catalyzed saddle-bridged surface
       (1 - lambda) log p(theta) + lambda log q_enz(theta), lowering delta_G^‡.
     - State-independent conformation-preconditioned symplectic HMC, reversible
       Apo <-> Holo allosteric binding/unbinding swaps, and Jacobian-corrected
       Induced-Fit Isomerization jumps (theta' = mu_k + L_k H_u L_j^{-1}(theta - mu_j))
       rapidly equilibrate orthogonal and curved wells. Only Apo draws are returned.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _greedy_nms(points: np.ndarray, scores: np.ndarray, radius: float, max_k: int) -> np.ndarray:
    order = np.argsort(scores)[::-1]
    chosen: list[int] = []
    for idx in order:
        pt = points[idx]
        if all(np.linalg.norm(pt - points[c]) >= radius for c in chosen):
            chosen.append(int(idx))
            if len(chosen) >= max_k:
                break
    return np.array(chosen, dtype=int)


def _eval_gmm_lpg(
    x: np.ndarray,
    log_w: np.ndarray,
    means: np.ndarray,
    ichols: np.ndarray,
    icovs: np.ndarray,
    logdets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (log_q, grad_log_q, comp_lp) for full-covariance Gaussian mixture."""
    dim = x.shape[1]
    diff = x[:, None, :] - means[None, :, :]
    white = np.einsum("kij,nkj->nki", ichols, diff)
    quad = np.sum(white**2, axis=-1)
    comp_lp = log_w[None, :] - 0.5 * dim * np.log(2.0 * np.pi) - logdets[None, :] - 0.5 * quad
    lq = logsumexp(comp_lp, axis=-1)
    resp = np.exp(comp_lp - lq[:, None])
    comp_grad = -np.einsum("kij,nkj->nki", icovs, diff)
    grad = np.sum(resp[:, :, None] * comp_grad, axis=1)
    return lq, grad, comp_lp


def _discover_enzyme_active_sites(
    target: object,
    dim: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Discover wells, conformational Cholesky factors, and saddle bridges (<= 2,800 evals)."""
    # 1. Multi-start damped ascent from 32 stratified seeds (896 evals)
    n_seeds = 32
    dirs = rng.standard_normal((n_seeds, dim))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
    x_s = dirs * rng.uniform(1.2, 3.2, size=(n_seeds, 1))
    x_s[:, 2:] *= 0.45

    for step in range(26):
        lp_s, g_s = target.log_prob_and_grad_batch(x_s)
        gn = np.linalg.norm(g_s, axis=-1, keepdims=True)
        lr = 0.28 * (0.88**step)
        x_s = x_s + lr * g_s / np.maximum(1.0, 0.35 * gn)

    lp_s, g_s = target.log_prob_and_grad_batch(x_s)
    keep = _greedy_nms(x_s, lp_s, radius=0.95, max_k=8)
    keep = keep[lp_s[keep] >= np.max(lp_s[keep]) - 15.0]
    well_modes = x_s[keep].copy()
    k_wells = len(well_modes)

    # 2. Local Hessian probe + short local HMC pocket exploration per well (~850 evals)
    eps_fd = 1e-3
    eye = np.eye(dim, dtype=np.float64)
    _, g0 = target.log_prob_and_grad_batch(well_modes)
    probes = (well_modes[:, None, :] + eps_fd * eye[None, :, :]).reshape(-1, dim)
    _, gp = target.log_prob_and_grad_batch(probes)
    gp = gp.reshape(k_wells, dim, dim)

    init_chols = []
    for k in range(k_wells):
        raw_h = -(gp[k] - g0[k][None, :]) / eps_fd
        eig_v, eig_q = np.linalg.eigh(0.5 * (raw_h + raw_h.T))
        cov_h = (eig_q * (1.0 / np.clip(eig_v, 0.35, 150.0))[None, :]) @ eig_q.T
        init_chols.append(np.linalg.cholesky(cov_h))
    init_chols_arr = np.array(init_chols)

    # Run 2 chains per well (2*K chains) for 45 short 2-leapfrog steps to capture curved banana spread!
    n_rep = 2
    xw = np.repeat(well_modes, n_rep, axis=0)
    lw_rep = np.repeat(init_chols_arr, n_rep, axis=0)
    xw = xw + 0.25 * np.einsum("nij,nj->ni", lw_rep, rng.standard_normal(xw.shape))
    lpw, gw = target.log_prob_and_grad_batch(xw)
    traces = []

    for step in range(45):
        u0 = rng.standard_normal(xw.shape)
        eps_w = 0.38
        qw = xw.copy()
        uw = u0 + 0.5 * eps_w * np.einsum("nji,nj->ni", lw_rep, gw)
        for lf in range(2):
            qw = qw + eps_w * np.einsum("nij,nj->ni", lw_rep, uw)
            lp_q, g_q = target.log_prob_and_grad_batch(qw)
            kick = np.einsum("nji,nj->ni", lw_rep, g_q)
            uw = uw + (eps_w if lf == 0 else 0.5 * eps_w) * kick
        dh = (-lp_q + 0.5 * np.sum(uw**2, axis=-1)) - (-lpw + 0.5 * np.sum(u0**2, axis=-1))
        acc = np.isfinite(dh) & (np.log(rng.uniform(size=len(xw))) < -np.where(np.isfinite(dh), dh, np.inf))
        xw = np.where(acc[:, None], qw, xw)
        lpw = np.where(acc, lp_q, lpw)
        gw = np.where(acc[:, None], g_q, gw)
        if step >= 10:
            traces.append(xw.reshape(k_wells, n_rep, dim).copy())

    tr_arr = np.transpose(np.array(traces), (1, 0, 2, 3)).reshape(k_wells, -1, dim)
    well_means = np.empty((k_wells, dim), dtype=np.float64)
    well_covs = np.empty((k_wells, dim, dim), dtype=np.float64)
    well_chols = np.empty((k_wells, dim, dim), dtype=np.float64)

    for k in range(k_wells):
        pts_k = tr_arr[k]
        mu_k = np.mean(pts_k, axis=0)
        dk = pts_k - mu_k[None, :]
        emp_cov = (dk.T @ dk) / max(len(pts_k) - 1, 1)
        hess_cov = init_chols_arr[k] @ init_chols_arr[k].T
        # Blend empirical pocket spread (captures curved banana envelope!) with local Hessian
        cov_k = 0.72 * emp_cov + 0.28 * hess_cov + 0.015 * eye
        well_means[k] = mu_k
        well_covs[k] = cov_k
        well_chols[k] = np.linalg.cholesky(cov_k)

    # 3. Free-energy importance calibration across discovered conformations (480 evals)
    broad_chols = 1.18 * well_chols
    broad_ichols = np.linalg.inv(broad_chols)
    broad_icovs = np.einsum("kji,kjl->kil", broad_ichols, broad_ichols)
    broad_logdets = np.sum(np.log(np.diagonal(broad_chols, axis1=1, axis2=2)), axis=1)
    w_unif = np.full(k_wells, 1.0 / k_wells)

    n_cal = 480
    c_idx = rng.choice(k_wells, size=n_cal)
    x_cal = well_means[c_idx] + np.einsum("nij,nj->ni", broad_chols[c_idx], rng.standard_normal((n_cal, dim)))
    lp_cal = target.log_prob_batch(x_cal)
    lq_cal, _, comp_cal = _eval_gmm_lpg(
        x_cal, np.log(w_unif), well_means, broad_ichols, broad_icovs, broad_logdets
    )
    lw_cal = lp_cal - lq_cal
    w_is = np.exp(lw_cal - logsumexp(lw_cal))
    resp_cal = np.exp(comp_cal - lq_cal[:, None])
    well_weights = np.maximum(np.sum(w_is[:, None] * resp_cal, axis=0), 0.03)
    well_weights /= np.sum(well_weights)

    # 4. Assemble Holo Active-Site + Saddle-Bridge Mixture q_enz
    enz_means = list(well_means)
    enz_chols = list(1.15 * well_chols)
    enz_weights = list(0.80 * well_weights)

    bridge_pairs = [(i, j) for i in range(k_wells) for j in range(i + 1, k_wells)]
    if bridge_pairs:
        bw = 0.20 / len(bridge_pairs)
        for i, j in bridge_pairs:
            mid = 0.5 * (well_means[i] + well_means[j])
            delta = well_means[j] - well_means[i]
            cov_b = 0.5 * (well_covs[i] + well_covs[j]) + 0.28 * np.outer(delta, delta) + 0.04 * eye
            enz_means.append(mid)
            enz_chols.append(np.linalg.cholesky(cov_b))
            enz_weights.append(bw)
    else:
        enz_weights = list(well_weights)

    ew_arr = np.array(enz_weights, dtype=np.float64)
    ew_arr /= np.sum(ew_arr)
    ec_arr = np.array(enz_chols, dtype=np.float64)
    eic_arr = np.linalg.inv(ec_arr)

    return {
        "well_weights": well_weights,
        "well_log_w": np.log(well_weights),
        "well_means": well_means,
        "well_chols": well_chols,
        "well_ichols": np.linalg.inv(well_chols),
        "well_icovs": np.einsum("kji,kjl->kil", np.linalg.inv(well_chols), np.linalg.inv(well_chols)),
        "well_logdets": np.sum(np.log(np.diagonal(well_chols, axis1=1, axis2=2)), axis=1),
        "assign_ichols": broad_ichols,
        "assign_icovs": broad_icovs,
        "assign_logdets": broad_logdets,
        "enz_log_w": np.log(ew_arr),
        "enz_means": np.array(enz_means, dtype=np.float64),
        "enz_chols": ec_arr,
        "enz_ichols": eic_arr,
        "enz_icovs": np.einsum("kji,kjl->kil", eic_arr, eic_arr),
        "enz_logdets": np.sum(np.log(np.diagonal(ec_arr, axis1=1, axis2=2)), axis=1),
    }


def _well_assignment_probs(x: np.ndarray, enz: dict[str, np.ndarray]) -> np.ndarray:
    """Normalized soft conformation assignment probabilities r_j(x) in (N, K)."""
    _, _, comp_lp = _eval_gmm_lpg(
        x,
        enz["well_log_w"],
        enz["well_means"],
        enz["assign_ichols"],
        enz["assign_icovs"],
        enz["assign_logdets"],
    )
    # Add tiny uniform floor so r_j(x) > 0 everywhere on R^D (strictly ergodic & reversible)
    k_w = comp_lp.shape[1]
    probs = 0.995 * np.exp(comp_lp - logsumexp(comp_lp, axis=-1, keepdims=True)) + 0.005 / k_w
    return probs / np.sum(probs, axis=-1, keepdims=True)


def run_enzyme_catalysis_sampler(
    target: object,
    dim: int,
    seed: int = 0,
) -> np.ndarray:
    """Run 8-chain Enzymatic Allosteric Catalysis + Induced-Fit Isomerization MCMC."""
    rng = np.random.default_rng(seed)

    # Frozen warmup (~2,300 evals)
    enz = _discover_enzyme_active_sites(target, dim, rng)
    k_wells = len(enz["well_weights"])
    lam_holo = 0.72

    def _holo_lpg_from_raw(
        x_in: np.ndarray, lp_raw: np.ndarray, g_raw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        lq_e, gq_e, _ = _eval_gmm_lpg(
            x_in,
            enz["enz_log_w"],
            enz["enz_means"],
            enz["enz_ichols"],
            enz["enz_icovs"],
            enz["enz_logdets"],
        )
        return (1.0 - lam_holo) * lp_raw + lam_holo * lq_e, (1.0 - lam_holo) * g_raw + lam_holo * gq_e

    n_chains = 8
    n_burn = 35
    n_keep = 365
    n_tot = 2 * n_chains  # First 8 = Apo (exact target!), Last 8 = Holo (catalyzed bridge)

    # Initialize Apo & Holo from discovered well conformations
    init_c = rng.choice(k_wells, size=n_tot, p=enz["well_weights"])
    x_all = enz["well_means"][init_c] + np.einsum(
        "nij,nj->ni", enz["well_chols"][init_c], rng.standard_normal((n_tot, dim))
    )
    lp_p, g_p = target.log_prob_and_grad_batch(x_all)

    # Preconditioner bank: K well Choleskys + 1 fine local isotropic metric (for banana curvature!)
    metric_bank = np.concatenate(
        [0.82 * enz["well_chols"], (0.19 * np.eye(dim))[None, :, :]], axis=0
    )
    n_metrics = len(metric_bank)

    apo_chains = np.zeros((n_chains, n_keep, dim), dtype=np.float64)

    for step in range(n_burn + n_keep):
        # --- Kernel A: State-Independent Conformation-Preconditioned HMC (2 leapfrog steps = 32 evals) ---
        m_choices = rng.integers(0, n_metrics, size=n_tot)
        l_mats = metric_bank[m_choices]  # (16, D, D)
        eps_vec = rng.uniform(0.55, 0.78, size=(n_tot, 1))
        u0 = rng.standard_normal((n_tot, dim))

        lp_holo0, g_holo0 = _holo_lpg_from_raw(x_all[n_chains:], lp_p[n_chains:], g_p[n_chains:])
        pi0 = np.concatenate([lp_p[:n_chains], lp_holo0])
        g_pi0 = np.concatenate([g_p[:n_chains], g_holo0])

        q = x_all.copy()
        u = u0 + 0.5 * eps_vec * np.einsum("nji,nj->ni", l_mats, g_pi0)
        for lf in range(2):
            q = q + eps_vec * np.einsum("nij,nj->ni", l_mats, u)
            lp_q_raw, g_q_raw = target.log_prob_and_grad_batch(q)
            lp_q_holo, g_q_holo = _holo_lpg_from_raw(q[n_chains:], lp_q_raw[n_chains:], g_q_raw[n_chains:])
            pi_q = np.concatenate([lp_q_raw[:n_chains], lp_q_holo])
            g_pi_q = np.concatenate([g_q_raw[:n_chains], g_q_holo])
            kick = np.einsum("nji,nj->ni", l_mats, g_pi_q)
            u = u + (eps_vec if lf == 0 else 0.5 * eps_vec) * kick

        dh = (-pi_q + 0.5 * np.sum(u**2, axis=-1)) - (-pi0 + 0.5 * np.sum(u0**2, axis=-1))
        valid = np.isfinite(dh)
        acc = valid & (np.log(rng.uniform(size=n_tot)) < -np.where(valid, dh, np.inf))
        x_all = np.where(acc[:, None], q, x_all)
        lp_p = np.where(acc, lp_q_raw, lp_p)
        g_p = np.where(acc[:, None], g_q_raw, g_p)

        # --- Kernel B: Reversible Allosteric Apo <-> Holo Binding/Unbinding Swap (0 extra evals!) ---
        perm = rng.permutation(n_chains)
        holo_idx = n_chains + perm
        lq_apo, _, _ = _eval_gmm_lpg(
            x_all[:n_chains],
            enz["enz_log_w"],
            enz["enz_means"],
            enz["enz_ichols"],
            enz["enz_icovs"],
            enz["enz_logdets"],
        )
        lq_holo, _, _ = _eval_gmm_lpg(
            x_all[holo_idx],
            enz["enz_log_w"],
            enz["enz_means"],
            enz["enz_ichols"],
            enz["enz_icovs"],
            enz["enz_logdets"],
        )
        # Exact replica-exchange log acceptance ratio: lam_holo * [(lp(y) - lq(y)) - (lp(x) - lq(x))]
        log_alpha_swap = lam_holo * ((lp_p[holo_idx] - lq_holo) - (lp_p[:n_chains] - lq_apo))
        do_swap = np.isfinite(log_alpha_swap) & (np.log(rng.uniform(size=n_chains)) < log_alpha_swap)
        for c in range(n_chains):
            if do_swap[c]:
                h_i = int(holo_idx[c])
                x_all[c], x_all[h_i] = x_all[h_i].copy(), x_all[c].copy()
                lp_p[c], lp_p[h_i] = lp_p[h_i], lp_p[c]
                g_p[c], g_p[h_i] = g_p[h_i].copy(), g_p[c].copy()

        # --- Kernel C: Reversible Induced-Fit Conformational Isomerization (16 evals) ---
        if k_wells >= 2:
            r_curr = _well_assignment_probs(x_all, enz)
            w_prior = enz["well_weights"]

            src_j = np.array([rng.choice(k_wells, p=r_curr[i]) for i in range(n_tot)], dtype=int)
            dst_k = np.empty(n_tot, dtype=int)
            log_p_fwd = np.empty(n_tot, dtype=np.float64)
            log_p_rev_dest = np.empty(n_tot, dtype=np.float64)

            for i in range(n_tot):
                ji = src_j[i]
                p_dst = w_prior.copy()
                p_dst[ji] = 0.0
                p_dst /= np.sum(p_dst)
                ki = int(rng.choice(k_wells, p=p_dst))
                dst_k[i] = ki
                log_p_fwd[i] = np.log(r_curr[i, ji]) + np.log(p_dst[ki])
                # Reverse destination probability P(j | k)
                p_rev_d = w_prior[ji] / (1.0 - w_prior[ki])
                log_p_rev_dest[i] = np.log(p_rev_d)

            # Random Householder reflection involution H_u = I - 2 u u^T (H_u^{-1} = H_u, |det| = 1)
            u_vec = rng.standard_normal((n_tot, dim))
            u_vec /= np.maximum(np.linalg.norm(u_vec, axis=-1, keepdims=True), 1e-12)

            dx_src = x_all - enz["well_means"][src_j]
            z_lat = np.einsum("nij,nj->ni", enz["well_ichols"][src_j], dx_src)
            z_ref = z_lat - 2.0 * np.sum(z_lat * u_vec, axis=-1, keepdims=True) * u_vec
            x_prop = enz["well_means"][dst_k] + np.einsum("nij,nj->ni", enz["well_chols"][dst_k], z_ref)

            lp_prop_raw, g_prop_raw = target.log_prob_and_grad_batch(x_prop)
            r_prop = _well_assignment_probs(x_prop, enz)
            log_p_rev = np.log(r_prop[np.arange(n_tot), dst_k]) + log_p_rev_dest
            log_jac = enz["well_logdets"][dst_k] - enz["well_logdets"][src_j]

            lp_curr_holo, _ = _holo_lpg_from_raw(x_all[n_chains:], lp_p[n_chains:], g_p[n_chains:])
            lp_prop_holo, _ = _holo_lpg_from_raw(
                x_prop[n_chains:], lp_prop_raw[n_chains:], g_prop_raw[n_chains:]
            )
            pi_curr = np.concatenate([lp_p[:n_chains], lp_curr_holo])
            pi_prop = np.concatenate([lp_prop_raw[:n_chains], lp_prop_holo])

            log_alpha_iso = (pi_prop - pi_curr) + (log_p_rev - log_p_fwd) + log_jac
            acc_iso = np.isfinite(log_alpha_iso) & (
                np.log(rng.uniform(size=n_tot)) < np.where(np.isfinite(log_alpha_iso), log_alpha_iso, -np.inf)
            )
            x_all = np.where(acc_iso[:, None], x_prop, x_all)
            lp_p = np.where(acc_iso, lp_prop_raw, lp_p)
            g_p = np.where(acc_iso[:, None], g_prop_raw, g_p)

        if step >= n_burn:
            apo_chains[:, step - n_burn, :] = x_all[:n_chains]

    return apo_chains
