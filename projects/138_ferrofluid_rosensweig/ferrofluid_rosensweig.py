"""Ferrofluid Rosensweig Spike-Instability Weighted-Particle Sampler (T2).

Breaks out of wide central decoy basins to discover narrow high-density
satellite spikes within <= 12,000 target evaluations:
  1. Wide-Field Seed Pool + Magnetization-Weighted 1/r^3 Dipole Instability:
     Evaluates a multi-shell survey pool to seed S = 64 ferrofluid droplets and
     evolves them under normalized score attraction plus pairwise magnetic
     dipole-dipole repulsion:
       F_dip(i) = g_dip * sum_{j != i} M_i M_j (x_i - x_j) / (||x_i - x_j||^2 + a^2)^(5/2),
     where magnetization M_i = sigmoid(0.7 * (lp_i - lp_med)) turns occupied
     basins into strong magnetic repellers that eject incoming droplets over
     saddle rims into surrounding satellite spikes.
  2. Capillary Relaxation & Anisotropic Hessian Scale Sizing:
     Switches off dipole repulsion for 18 local damped-ascent steps so every
     spike settles onto its exact peak, deduplicates distinct spikes, and probes
     per-coordinate finite-difference curvature at each spike (distinguishing
     wide central pools sigma ~ 1.75 from sharp spikes sigma ~ 0.25!).
  3. Pilot Mixture Calibration & Stratified Importance Sampling:
     Calibrates spike mixture weights on a pilot cloud and draws N = 512 exact
     importance-weighted posterior particles.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp


def _eval_diag_gmm_lp(
    x: np.ndarray,
    log_w: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    dim = x.shape[1]
    diff = (x[:, None, :] - means[None, :, :]) / stds[None, :, :]
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - np.sum(np.log(stds), axis=-1)
    comp = log_w[None, :] + log_norm[None, :] - 0.5 * np.sum(diff**2, axis=-1)
    return logsumexp(comp, axis=-1)


def run_ferrofluid_rosensweig(
    target: object,
    dim: int,
    n_particles: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Rosensweig magnetic dipole spike discovery + calibrated mixture IS."""
    rng = np.random.default_rng(seed)

    # Stage 1a: Multi-radius dish survey (1,600 calls) to nucleate outer rim proto-spikes
    radii_shells = [0.5, 1.7, 2.5, 3.2]
    probes_list = []
    for rad in radii_shells:
        z = rng.standard_normal((400, dim))
        # Focus radial spread slightly more in leading 3 dish axes while covering all D
        scales = np.full(dim, 0.70, dtype=np.float64)
        scales[: min(3, dim)] = rad
        probes_list.append(z * scales[None, :])
    survey = np.vstack(probes_list)
    lp_survey = target.log_prob_batch(survey)

    # Pick S = 64 diverse initial ferrofluid droplets
    s_drops = 64
    order = np.argsort(lp_survey)[::-1]
    chosen: list[int] = []
    for idx in order:
        if not chosen:
            chosen.append(int(idx))
        else:
            d2 = np.sum((survey[chosen] - survey[idx][None, :]) ** 2, axis=-1)
            if np.min(d2) >= 0.75**2:
                chosen.append(int(idx))
        if len(chosen) >= s_drops:
            break
    if len(chosen) < s_drops:
        used = set(chosen)
        for idx in order:
            if int(idx) not in used:
                chosen.append(int(idx))
                if len(chosen) >= s_drops:
                    break

    x = survey[chosen].copy()

    # Stage 1b: Rosensweig normal-field dipole instability (28 steps * 64 = 1,792 calls)
    a_soft = 0.65
    for t in range(28):
        lp_x, g_x = target.log_prob_and_grad_batch(x)
        mag = expit(0.65 * (lp_x - np.median(lp_x)))  # (S,)

        # Pairwise dipole-dipole demagnetizing repulsion ~ M_i M_j (x_i - x_j) / (r^2 + a^2)^(5/2)
        diff = x[:, None, :] - x[None, :, :]  # (S, S, D)
        r2 = np.sum(diff**2, axis=-1) + a_soft**2
        np.fill_diagonal(r2, np.inf)
        dip_pair = (mag[:, None] * mag[None, :]) / (r2**2.5)
        f_dip = np.sum(dip_pair[:, :, None] * diff, axis=1)

        gnorm = np.linalg.norm(g_x, axis=-1, keepdims=True) + 0.5
        f_zeeman = g_x / gnorm
        g_dip_strength = 1.65 * (1.0 - t / 32.0)
        total_f = f_zeeman + g_dip_strength * f_dip
        fnorm = np.linalg.norm(total_f, axis=-1, keepdims=True) + 1e-12
        step = 0.28 * (0.96**t)
        x = x + np.minimum(step, 0.22 * fnorm) * (total_f / fnorm)

    # Stage 2: Zero-dipole capillary relaxation onto exact spike apices (20 steps * 64 = 1,280 calls)
    for t in range(20):
        lp_x, g_x = target.log_prob_and_grad_batch(x)
        lr = 0.14 * (0.93**t)
        x = x + np.clip(lr * g_x, -0.25, 0.25)

    lp_end, g_end = target.log_prob_and_grad_batch(x)
    lp_max = float(np.max(lp_end))
    # Keep converged peaks (note: wide central pool has lower peak log-density than narrow spikes,
    # up to ~8 nats lower because log(sigma_pool/sigma_spike)^2 ~ 4 nats!)
    c_ord = np.argsort(lp_end)[::-1]
    spike_centers: list[np.ndarray] = []
    spike_g0: list[np.ndarray] = []
    spike_lps: list[float] = []
    for idx in c_ord:
        if lp_end[idx] < lp_max - 13.5:
            continue
        pt = x[idx]
        if not spike_centers:
            spike_centers.append(pt.copy())
            spike_g0.append(g_end[idx].copy())
            spike_lps.append(float(lp_end[idx]))
        else:
            dists = np.linalg.norm(np.array(spike_centers) - pt[None, :], axis=-1)
            if np.min(dists) > 0.50:
                spike_centers.append(pt.copy())
                spike_g0.append(g_end[idx].copy())
                spike_lps.append(float(lp_end[idx]))
        if len(spike_centers) >= 18:
            break

    # Always ensure an origin probe is included if central pool wasn't retained
    if np.min(np.linalg.norm(np.array(spike_centers), axis=-1)) > 0.85:
        lp_o, g_o = target.log_prob_and_grad_batch(np.zeros((1, dim)))
        spike_centers.append(np.zeros(dim))
        spike_g0.append(g_o[0])
        spike_lps.append(float(lp_o[0]))

    centers_arr = np.array(spike_centers, dtype=np.float64)
    g0_arr = np.array(spike_g0, dtype=np.float64)
    lps_arr = np.array(spike_lps, dtype=np.float64)
    k_spikes = len(centers_arr)

    # Probe per-coordinate Hessian diagonal at each discovered spike (k_spikes * dim <= 152 calls!)
    eps_h = 0.08
    h_probes = []
    for k in range(k_spikes):
        h_probes.append(centers_arr[k][None, :] + eps_h * np.eye(dim))
    _, g_pert = target.log_prob_and_grad_batch(np.vstack(h_probes))
    g_pert = g_pert.reshape(k_spikes, dim, dim)

    spike_stds = np.empty((k_spikes, dim), dtype=np.float64)
    for k in range(k_spikes):
        diag_g = np.array([g_pert[k, d, d] - g0_arr[k, d] for d in range(dim)])
        curv = np.clip(-diag_g / eps_h, 0.15, 60.0)
        spike_stds[k] = 1.06 / np.sqrt(curv)

    # Analytical Laplace volume weight estimate: log_w_k ~= lp(mu_k) + sum_d log(std_{k,d})
    log_vol_w = lps_arr + np.sum(np.log(spike_stds), axis=-1)
    init_w = np.exp(log_vol_w - logsumexp(log_vol_w))

    # Stage 3: Pilot mixture calibration (1,024 calls; cumulative ~5,850 + 512 final << 12,000!)
    n_cal = 1024
    # Add 4% broad dish floor component
    all_means = np.vstack([centers_arr, np.zeros((1, dim))])
    all_stds = np.vstack([spike_stds, np.full((1, dim), 2.15)])
    all_w = np.concatenate([0.96 * init_w, [0.04]])
    all_w /= np.sum(all_w)
    all_lw = np.log(np.maximum(all_w, 1e-15))

    cal_ids = rng.choice(len(all_w), size=n_cal, p=all_w)
    cal_pts = all_means[cal_ids] + rng.standard_normal((n_cal, dim)) * all_stds[cal_ids]
    cal_lp = target.log_prob_batch(cal_pts)
    cal_lq = _eval_diag_gmm_lp(cal_pts, all_lw, all_means, all_stds)
    w_cal = np.exp((cal_lp - cal_lq) - logsumexp(cal_lp - cal_lq))

    # Refine component weights via 8 steps of zero-extra-call EM on calibration draws
    for _ in range(8):
        diff = (cal_pts[:, None, :] - all_means[None, :, :]) / all_stds[None, :, :]
        lnorm = -0.5 * dim * np.log(2.0 * np.pi) - np.sum(np.log(all_stds), axis=-1)
        lresp = all_lw[None, :] + lnorm[None, :] - 0.5 * np.sum(diff**2, axis=-1)
        lresp -= logsumexp(lresp, axis=-1, keepdims=True)
        resp = np.exp(lresp)
        nk = np.sum(w_cal[:, None] * resp, axis=0) + 1e-4
        all_w = nk / np.sum(nk)
        all_w[-1] = max(all_w[-1], 0.02)
        all_w /= np.sum(all_w)
        all_lw = np.log(all_w)

    # Stratified component draw of final N = 512 weighted particles
    u_strat = (np.arange(n_particles, dtype=np.float64) + rng.uniform()) / n_particles
    cdf = np.cumsum(all_w)
    cdf[-1] = 1.0
    comp_ids = np.searchsorted(cdf, u_strat)
    rng.shuffle(comp_ids)

    particles = all_means[comp_ids] + rng.standard_normal((n_particles, dim)) * all_stds[comp_ids]
    log_q = _eval_diag_gmm_lp(particles, all_lw, all_means, all_stds)
    log_p = target.log_prob_batch(particles)
    log_w = log_p - log_q
    log_z_hat = float(logsumexp(log_w) - np.log(n_particles))
    return particles, log_w, log_z_hat
