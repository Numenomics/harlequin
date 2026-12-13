"""Mycorrhizal Carbon-Phosphorus Walrasian Barter Market (T2, Weighted Particles).

Prevents monoculture mode collapse on unequal-peak multimodal posteriors by
coupling two complementary biological market currencies across a hyphal network:
  1. Tree Carbon (C_i = exp(beta_t * log p(theta_i))): favors high posterior density.
  2. Fungal Phosphorus (P_i = rho_hat(theta_i)^(-gamma_t)): local hyphal scarcity
     estimated via an adaptive Gaussian crowding kernel, capped naturally in empty
     desert by the self-hypha diagonal term j = i.
At Walrasian market clearing (C_i * P_i = const), hyphal density allocates by
basin integral mass rho_hat(theta) ~= p(theta) rather than peak height, rescuing
wider lower-peak understory niches (~20x lower peak density than canopy modes).
Surviving guild hubs are polished via damped score ascent, shaped by local
directional Hessian probes, and calibrated via AMIS importance-weighted EM.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _systematic_resample(rng: np.random.Generator, probs: np.ndarray, n_out: int) -> np.ndarray:
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u = (rng.uniform() + np.arange(n_out, dtype=np.float64)) / n_out
    return np.searchsorted(cdf, u)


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


def _eval_full_gmm_comp(
    x: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    chols: np.ndarray,
) -> np.ndarray:
    """Return component log-responsibilities (N, K) for full-Cholesky GMM."""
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


def run_mycorrhizal_barter(
    target: object,
    dim: int,
    n_particles: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Walrasian Carbon-Phosphorus hyphal barter + guild Hessian AMIS."""
    rng = np.random.default_rng(seed)

    # Stage 1: Stratified spore dispersal across canopy core + outer mineral floor
    n_hyphae = 320
    n_core = 100
    n_outer = n_hyphae - n_core
    x_core = rng.normal(0.0, 1.15, size=(n_core, dim))
    dirs_outer = rng.standard_normal((n_outer, dim))
    dirs_outer /= np.maximum(np.linalg.norm(dirs_outer, axis=-1, keepdims=True), 1e-12)
    rads_outer = rng.uniform(1.85, 3.55, size=(n_outer, 1))
    x_outer = dirs_outer * rads_outer
    x_outer[:, 3:] = rng.normal(0.0, 0.75, size=(n_outer, max(0, dim - 3)))
    x = np.vstack([x_core, x_outer])

    archive_x: list[np.ndarray] = []
    archive_lp: list[np.ndarray] = []

    n_seasons = 8
    betas = np.linspace(0.20, 1.00, n_seasons)
    gammas = np.linspace(0.75, 0.95, n_seasons)
    bandwidths = np.linspace(0.90, 0.50, n_seasons)

    # Stage 2: 8 Symbiotic Carbon-Phosphorus Barter Seasons (2,560 evals)
    for t in range(n_seasons):
        lp, grad = target.log_prob_and_grad_batch(x)
        archive_x.append(x.copy())
        archive_lp.append(lp.copy())

        h_bw = bandwidths[t]
        diff = x[:, None, :] - x[None, :, :]
        dist2 = np.sum(diff**2, axis=-1)
        log_rho = (
            logsumexp(-0.5 * dist2 / (h_bw**2), axis=1)
            - np.log(n_hyphae)
            - 0.5 * dim * np.log(2.0 * np.pi * (h_bw**2))
        )

        # Walrasian barter utility: log(C_i) + log(P_i) = beta * lp - gamma * log_rho
        log_utility = betas[t] * lp - gammas[t] * log_rho

        # Preserve top 20 spatially diverse pioneer anchors against resampling drift
        anchor_idx = _greedy_nms(x, lp, radius=0.85, max_k=20)
        n_res = n_hyphae - len(anchor_idx)
        temper = 0.55 + 0.30 * (t / max(n_seasons - 1, 1))
        lu_scaled = temper * (log_utility - np.max(log_utility))
        probs = np.exp(lu_scaled - logsumexp(lu_scaled))
        res_idx = _systematic_resample(rng, probs, n_res)

        sel = np.concatenate([anchor_idx, res_idx])
        x = x[sel]
        grad_sel = grad[sel]

        lr = 0.24 * (0.85**t)
        noise_sd = 0.18 * (0.82**t)
        g_norm = np.linalg.norm(grad_sel, axis=-1, keepdims=True)
        drift = lr * grad_sel / np.maximum(1.0, 0.35 * g_norm)
        noise = rng.normal(0.0, noise_sd, size=x.shape)
        # Keep elite anchors noise-free in final 2 seasons to lock niche centers
        if t >= n_seasons - 2:
            noise[: len(anchor_idx)] *= 0.15
        x = x + drift + noise

    # Stage 3: Guild Hub Polishing & Full Local Hessian Extraction
    # Rank archived hyphae by market-cleared Carbon-Phosphorus utility (not raw peak height!)
    pool_x = np.vstack(archive_x[-4:])
    pool_lp = np.concatenate(archive_lp[-4:])
    diff_p = pool_x[:, None, :] - x[None, :, :]
    log_rho_p = logsumexp(-0.5 * np.sum(diff_p**2, axis=-1) / (0.55**2), axis=1)
    pool_barter_score = pool_lp - 0.90 * log_rho_p

    # Select up to 48 spatially separated guild candidates, polish all to mode peaks, THEN deduplicate!
    hub_idx = _greedy_nms(pool_x, pool_barter_score, radius=0.95, max_k=48)
    hubs = pool_x[hub_idx].copy()

    for step in range(11):
        lp_h, g_h = target.log_prob_and_grad_batch(hubs)
        gn = np.linalg.norm(g_h, axis=-1, keepdims=True)
        lr_h = 0.26 * (0.80**step)
        hubs = hubs + lr_h * g_h / np.maximum(1.0, 0.35 * gn)

    lp_h, g_h0 = target.log_prob_and_grad_batch(hubs)
    # Deduplicate converged guild hubs within radius 0.40
    keep_h = _greedy_nms(hubs, lp_h, radius=0.40, max_k=14)
    # Filter out spurious desert hubs > 18 nats below best peak
    keep_h = keep_h[lp_h[keep_h] >= np.max(lp_h[keep_h]) - 18.0]
    hubs = hubs[keep_h]
    g_h0 = g_h0[keep_h]
    k_guilds = len(hubs)

    eps_fd = 1e-3
    eye = np.eye(dim, dtype=np.float64)
    probes = (hubs[:, None, :] + eps_fd * eye[None, :, :]).reshape(-1, dim)
    _, g_probes = target.log_prob_and_grad_batch(probes)
    g_probes = g_probes.reshape(k_guilds, dim, dim)

    chols = []
    for k in range(k_guilds):
        raw_h = -(g_probes[k] - g_h0[k][None, :]) / eps_fd
        sym_h = 0.5 * (raw_h + raw_h.T)
        eigvals, eigvecs = np.linalg.eigh(sym_h)
        # Slightly broaden by 1.05x for robust importance tail coverage
        cov_k = (eigvecs * (1.05**2 / np.clip(eigvals, 0.16, 250.0))[None, :]) @ eigvecs.T
        chols.append(np.linalg.cholesky(cov_k))

    # Add 1 broad forest-floor defensive halo component
    means_all = np.vstack([hubs, np.zeros((1, dim), dtype=np.float64)])
    chols_all = np.concatenate([np.array(chols), (2.60 * np.eye(dim))[None, :, :]], axis=0)
    k_tot = k_guilds + 1
    halo_floor = 0.02
    weights = np.concatenate([np.full(k_guilds, (1.0 - halo_floor) / k_guilds), [halo_floor]])

    # Stage 4: AMIS Market-Clearing Guild Weight Calibration (640 evals)
    n_cal = 640
    cal_comp = rng.choice(k_tot, size=n_cal, p=weights)
    x_cal = means_all[cal_comp] + np.einsum("nij,nj->ni", chols_all[cal_comp], rng.standard_normal((n_cal, dim)))
    lp_cal = target.log_prob_batch(x_cal)
    lq0_cal = logsumexp(_eval_full_gmm_comp(x_cal, weights, means_all, chols_all), axis=-1)
    lw_cal = lp_cal - lq0_cal
    w_cal = np.exp(lw_cal - logsumexp(lw_cal))

    for _ in range(25):
        comp_mat = _eval_full_gmm_comp(x_cal, weights, means_all, chols_all)
        resp = np.exp(comp_mat - logsumexp(comp_mat, axis=-1, keepdims=True))
        new_w = np.sum(w_cal[:, None] * resp, axis=0)
        new_w = np.maximum(new_w, 1e-5)
        new_w[-1] = max(new_w[-1], 0.015)
        weights = new_w / np.sum(new_w)

    # Stage 5: Final Harvest of N=512 Exact Importance-Weighted Particles
    part_comp = rng.choice(k_tot, size=n_particles, p=weights)
    particles = means_all[part_comp] + np.einsum(
        "nij,nj->ni", chols_all[part_comp], rng.standard_normal((n_particles, dim))
    )
    log_q = logsumexp(_eval_full_gmm_comp(particles, weights, means_all, chols_all), axis=-1)
    log_p = target.log_prob_batch(particles)
    log_w = log_p - log_q
    log_z_hat = float(logsumexp(log_w) - np.log(n_particles))
    return particles, log_w, log_z_hat
