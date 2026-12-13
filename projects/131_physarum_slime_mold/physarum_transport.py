"""Physarum polycephalum Hagen-Poiseuille Vascular Network Transport (T2).

Approximates thin branched, looped, and filamentary posteriors as a living
protoplasmic tube network:
  1. Chemotactic Spore Settlement:
     Inoculates V spores across space and runs short normalized nutrient-gradient
     chemotaxis so spores land along the 1D vascular skeleton while recording
     secant curvature estimates of transverse vs ambient scales.
  2. Protoplasmic Mesh & Midpoint Nutrient Sensing:
     Connects settled junctions via a k-NN candidate tube graph and probes tube
     midpoints to penalize cross-void shortcuts in hydraulic resistance R_ij.
  3. Kirchhoff-Poiseuille Peristaltic Shuttle Streaming:
     Solves Kirchhoff pressure-flux equations A(D/R) p = b across multi-pair
     nutrient shuttle cycles and evolves conductivities via Tero et al.'s
     nonlinear Poiseuille law D <- (1 - gamma)*D + gamma * Q^mu / (kappa^mu + Q^mu).
  4. Anisotropic Vascular-Cylinder Tractable Mixture:
     Converts surviving high-conductivity tubes into tangent-aligned Gaussian
     cylinders calibrated by importance-weighted EM under <= 1,600 total calls.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _eval_gmm_log_prob(
    x: np.ndarray,
    log_weights: np.ndarray,
    means: np.ndarray,
    inv_chols: np.ndarray,
    log_dets: np.ndarray,
) -> np.ndarray:
    dim = x.shape[1]
    diff = x[:, None, :] - means[None, :, :]
    white = np.einsum("kij,nkj->nki", inv_chols, diff)
    quad = np.sum(white**2, axis=-1)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - log_dets[None, :]
    return logsumexp(log_weights[None, :] + log_norm - 0.5 * quad, axis=-1)


def _chemotactic_spores(
    target: object,
    dim: int,
    n_spores: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Settle spores onto the posterior ridge and estimate per-axis transverse scales."""
    x = rng.normal(0.0, 1.85, size=(n_spores, dim))
    lp, grad = target.log_prob_and_grad_batch(x)

    secant_curvs = []
    lrs = [0.26, 0.22, 0.18, 0.14, 0.11, 0.08]
    max_steps = [0.55, 0.45, 0.35, 0.28, 0.20, 0.15]
    for lr, cap in zip(lrs, max_steps):
        delta = np.clip(lr * grad, -cap, cap)
        x_next = x + delta
        lp_next, grad_next = target.log_prob_and_grad_batch(x_next)

        dx = x_next - x
        dg = grad_next - grad
        mask = np.abs(dx) > 1e-4
        curv_est = np.where(mask, np.maximum(-dg / np.where(mask, dx, 1.0), 0.2), np.nan)
        secant_curvs.append(curv_est)

        improve = lp_next >= lp - 0.25
        x = np.where(improve[:, None], x_next, 0.5 * (x + x_next))
        lp = np.where(improve, lp_next, lp)
        grad = np.where(improve[:, None], grad_next, grad)

    # Robust per-coordinate transverse scale from last 3 chemotaxis secants
    stacked = np.vstack(secant_curvs[-3:])
    med_curv = np.nanmedian(stacked, axis=0)
    med_curv = np.where(np.isfinite(med_curv), np.clip(med_curv, 0.4, 80.0), 4.0)
    coord_stds = 1.0 / np.sqrt(med_curv)

    # Deduplicate settled spores within radius 0.18 (keeping higher log_prob)
    order = np.argsort(lp)[::-1]
    keep_idx: list[int] = []
    for idx in order:
        if lp[idx] < np.max(lp) - 12.0:
            continue
        if not keep_idx:
            keep_idx.append(int(idx))
        else:
            d2 = np.sum((x[keep_idx] - x[idx][None, :]) ** 2, axis=-1)
            if np.min(d2) >= 0.18**2:
                keep_idx.append(int(idx))
        if len(keep_idx) >= 68:
            break

    if len(keep_idx) < 12:
        keep_idx = [int(i) for i in order[:20]]

    idx_arr = np.array(keep_idx, dtype=np.int64)
    return x[idx_arr], lp[idx_arr], coord_stds


def _build_knn_tubes(
    nodes: np.ndarray,
    k_neighbors: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct undirected k-NN candidate protoplasmic tubes."""
    n_v = len(nodes)
    dmat = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)

    edge_set: set[tuple[int, int]] = set()
    k_eff = min(k_neighbors, n_v - 1)
    for i in range(n_v):
        nbrs = np.argsort(dmat[i])[:k_eff]
        for j in nbrs:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            edge_set.add((a, b))

    edges = np.array(sorted(edge_set), dtype=np.int64)
    lengths = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=-1)
    midpoints = 0.5 * (nodes[edges[:, 0]] + nodes[edges[:, 1]])
    return edges, lengths, midpoints


def _run_poiseuille_shuttle(
    n_nodes: int,
    node_lp: np.ndarray,
    nodes: np.ndarray,
    edges: np.ndarray,
    resistances: np.ndarray,
    rng: np.random.Generator,
    n_cycles: int = 40,
) -> np.ndarray:
    """Evolve tube conductivities D_e via Kirchhoff pressure solves & Tero's Poiseuille ODE."""
    n_edges = len(edges)
    cond = np.ones(n_edges, dtype=np.float64)
    nutrient_w = np.exp(0.5 * (node_lp - np.max(node_lp)))
    nutrient_w /= np.sum(nutrient_w)

    gamma = 0.24
    mu_exp = 1.35
    kappa = 0.14

    u_idx = edges[:, 0]
    v_idx = edges[:, 1]
    reg_eye = 1e-7 * np.eye(n_nodes)

    for _ in range(n_cycles):
        g_eff = cond / np.maximum(resistances, 1e-4)
        lap = reg_eye.copy()
        np.add.at(lap, (u_idx, u_idx), g_eff)
        np.add.at(lap, (v_idx, v_idx), g_eff)
        np.add.at(lap, (u_idx, v_idx), -g_eff)
        np.add.at(lap, (v_idx, u_idx), -g_eff)

        # Batch 10 source-sink nutrient imbalances favoring distant vascular hubs
        n_pairs = 10
        rhs = np.zeros((n_nodes, n_pairs), dtype=np.float64)
        for p_i in range(n_pairs):
            src = int(rng.choice(n_nodes, p=nutrient_w))
            d_from_src = np.linalg.norm(nodes - nodes[src][None, :], axis=-1)
            sink_w = nutrient_w * (d_from_src + 0.1)
            sink_w[src] = 0.0
            s_sum = float(np.sum(sink_w))
            if s_sum <= 0.0:
                sink = (src + 1) % n_nodes
            else:
                sink = int(rng.choice(n_nodes, p=sink_w / s_sum))
            rhs[src, p_i] = 1.0
            rhs[sink, p_i] = -1.0

        pressures = np.linalg.solve(lap, rhs)  # (V, n_pairs)
        dp = np.abs(pressures[u_idx] - pressures[v_idx])  # (E, n_pairs)
        mean_flux = g_eff * np.mean(dp, axis=1)

        q_pow = mean_flux**mu_exp
        feedback = q_pow / (kappa**mu_exp + q_pow)
        cond = (1.0 - gamma) * cond + gamma * feedback
        cond = np.clip(cond, 1e-5, 5.0)

    return cond


def fit_and_sample_physarum(
    target: object,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Grow a Physarum vascular tube network and return exact normalized draws & log_q."""
    rng = np.random.default_rng(seed)

    # Stage 1: Chemotactic spore settlement (92 * 7 = 644 calls)
    nodes, node_lp, coord_stds = _chemotactic_spores(target, dim, n_spores=92, rng=rng)

    # Stage 2: Build k-NN candidate tube mesh & probe midpoints (~180-230 calls)
    edges, lengths, midpoints = _build_knn_tubes(nodes, k_neighbors=5)
    # Cap candidate edges if needed to stay well within 1,600 evaluation budget
    if len(edges) > 260:
        short_ord = np.argsort(lengths)[:260]
        edges, lengths, midpoints = edges[short_ord], lengths[short_ord], midpoints[short_ord]

    lp_mid, grad_mid = target.log_prob_and_grad_batch(midpoints)
    endpoint_avg = 0.5 * (node_lp[edges[:, 0]] + node_lp[edges[:, 1]])
    void_drop = np.maximum(0.0, endpoint_avg - lp_mid)
    resistances = (lengths + 0.08) * np.exp(np.minimum(1.35 * void_drop, 14.0))

    # Stage 3: Kirchhoff-Poiseuille peristaltic shuttle streaming (0 target calls)
    cond = _run_poiseuille_shuttle(len(nodes), node_lp, nodes, edges, resistances, rng)

    # Select top thickened vascular tubes ranked by Poiseuille conductivity * nutrient density
    tube_score = np.log(cond + 1e-8) + 0.45 * (lp_mid - np.max(lp_mid)) - 0.35 * void_drop
    n_tubes = min(38, len(edges))
    top_e = np.argsort(tube_score)[::-1][:n_tubes]

    # Nudge selected tube midpoints onto the exact filament spine via 1 damped score step
    g_top = grad_mid[top_e]
    gn_top = np.linalg.norm(g_top, axis=-1, keepdims=True) + 1e-12
    tube_centers = midpoints[top_e] + np.minimum(0.04, 0.08 / gn_top) * g_top

    # Build initial tangent-aligned vascular-cylinder Cholesky factors
    base_diag = np.clip(coord_stds, 0.15, 0.90) ** 2
    sig_perp_min = float(np.min(np.sqrt(base_diag)))
    tube_chols = np.zeros((n_tubes, dim, dim), dtype=np.float64)
    for k, e_idx in enumerate(top_e):
        u_node, v_node = nodes[edges[e_idx, 0]], nodes[edges[e_idx, 1]]
        seg = v_node - u_node
        seg_len = float(np.linalg.norm(seg))
        tang = seg / (seg_len + 1e-12)
        sig_par = max(0.62 * seg_len, 1.3 * sig_perp_min)
        cov_k = np.diag(base_diag) + max(0.0, sig_par**2 - sig_perp_min**2) * np.outer(tang, tang)
        cov_k = 0.5 * (cov_k + cov_k.T) + 1e-6 * np.eye(dim)
        tube_chols[k] = np.linalg.cholesky(cov_k)

    inv_chols_init = np.linalg.inv(tube_chols)
    log_dets_init = np.sum(np.log(np.diagonal(tube_chols, axis1=1, axis2=2)), axis=1)
    log_w_init = np.full(n_tubes, -np.log(n_tubes), dtype=np.float64)

    # Stage 4: Calibration pilot draws from the vascular skeleton (remaining budget ~650 calls)
    rem_budget = getattr(target, "max_evals", 1600) - getattr(target, "eval_count", 0)
    n_cal = max(120, min(620, rem_budget))
    cal_comp = rng.integers(0, n_tubes, size=n_cal)
    cal_z = rng.standard_normal((n_cal, dim))
    cal_pts = tube_centers[cal_comp] + np.einsum("nij,nj->ni", tube_chols[cal_comp], cal_z)
    cal_lp = target.log_prob_batch(cal_pts)
    cal_lq = _eval_gmm_log_prob(cal_pts, log_w_init, tube_centers, inv_chols_init, log_dets_init)

    lw_cal = cal_lp - cal_lq
    w_cal = np.exp(lw_cal - logsumexp(lw_cal))

    # Zero-extra-call importance-weighted EM to refine vascular cylinder weights & covariances
    comp_w = np.full(n_tubes, 1.0 / n_tubes, dtype=np.float64)
    means_em = tube_centers.copy()
    covs_em = np.einsum("kij,klj->kil", tube_chols, tube_chols)
    prior_covs = covs_em.copy()

    for _ in range(10):
        chols_em = np.linalg.cholesky(covs_em)
        inv_c = np.linalg.inv(chols_em)
        ld_c = np.sum(np.log(np.diagonal(chols_em, axis1=1, axis2=2)), axis=1)

        diff = cal_pts[:, None, :] - means_em[None, :, :]
        white = np.einsum("kij,nkj->nki", inv_c, diff)
        quad = np.sum(white**2, axis=-1)
        log_resp = np.log(np.maximum(comp_w, 1e-12))[None, :] - 0.5 * quad - ld_c[None, :]
        log_resp -= logsumexp(log_resp, axis=-1, keepdims=True)
        resp = np.exp(log_resp)

        eff_w = w_cal[:, None] * resp
        nk = np.sum(eff_w, axis=0) + 1e-6
        comp_w = nk / np.sum(nk)

        # Empirical-Bayes shrinkage toward vascular tube geometry prevents collapse on sparse tubes
        shrink = (nk / (nk + 0.015))[:, None]
        raw_means = (eff_w.T @ cal_pts) / nk[:, None]
        means_em = shrink * raw_means + (1.0 - shrink) * tube_centers

        diff_new = cal_pts[:, None, :] - means_em[None, :, :]
        emp_cov = np.einsum("nk,nki,nkj->kij", eff_w, diff_new, diff_new) / nk[:, None, None]
        s_cov = (nk / (nk + 0.035))[:, None, None]
        covs_em = s_cov * emp_cov + (1.0 - s_cov) * prior_covs + (0.06**2) * np.eye(dim)[None, :, :]
        covs_em = 0.5 * (covs_em + np.swapaxes(covs_em, 1, 2))

    chols_final = np.linalg.cholesky(covs_em)

    # 1.5% broad defensive protoplasmic halo for guaranteed tail safety
    halo_w = 0.015
    g_mean = np.sum(w_cal[:, None] * cal_pts, axis=0)
    g_diff = cal_pts - g_mean[None, :]
    g_cov = 2.0 * (np.einsum("n,ni,nj->ij", w_cal, g_diff, g_diff) + 0.35 * np.eye(dim))
    halo_chol = np.linalg.cholesky(0.5 * (g_cov + g_cov.T))

    all_w = np.concatenate([(1.0 - halo_w) * comp_w, [halo_w]])
    all_means = np.vstack([means_em, g_mean[None, :]])
    all_chols = np.concatenate([chols_final, halo_chol[None, :, :]], axis=0)
    all_inv_chols = np.linalg.inv(all_chols)
    all_log_dets = np.sum(np.log(np.diagonal(all_chols, axis1=1, axis2=2)), axis=1)
    all_log_w = np.log(np.maximum(all_w, 1e-15))
    all_log_w -= logsumexp(all_log_w)

    probs = np.exp(all_log_w)
    probs /= np.sum(probs)
    s_comp = rng.choice(len(probs), size=n_samples, p=probs)
    s_z = rng.standard_normal((n_samples, dim))
    samples = all_means[s_comp] + np.einsum("nij,nj->ni", all_chols[s_comp], s_z)
    log_q = _eval_gmm_log_prob(samples, all_log_w, all_means, all_inv_chols, all_log_dets)
    return samples, log_q
