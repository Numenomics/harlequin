"""Plummer-Poisson Dark-Matter Halo & Householder Einstein-Lensing MCMC (T2).

Solves multimodal 'Galaxies in a Cosmic Void' targets in three stages:
  1. Wide-Field Cosmic Survey & Proto-Clump Gravitational Collapse:
     Stratified multi-shell survey probes + normalized gradient ascent locate
     luminous baryonic galaxies {xi_a} and calibrate local scale & mass {m_a}.
  2. Frozen Plummer-Poisson Dark-Matter Halo:
     Constructs the softened Newtonian gravitational potential
       Phi_DM(theta) = sum_a m_a / (||theta - xi_a||^2 + r_c^2)^(p/2),
     whose long-range 1/r^2 attraction bridges zero-gradient cosmic voids via
     Lagrange L1 gravitational filaments at zero target-evaluation cost.
  3. Exact Two-Sector MCMC + Reversible Einstein-Lensing Jumps:
     Alternates (a) Dark-Halo HMC + exact Baryon-Dark replica swaps,
     (b) local galaxy-scale HMC on p(x), and (c) isometric Householder
     gravitational-lensing reflections across inter-galaxy optical axes with
     tidal-basin reversibility and exact Hastings ratios.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _discover_galaxies(
    target: object,
    dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Wide-field cosmic survey + normalized gradient ascent into galaxy cores."""
    # Multi-shell wide-field survey (2,400 evaluations)
    shells = [0.4, 2.2, 3.8, 5.0]
    n_per_shell = 600
    probes_list = []
    for rad in shells:
        dirs = rng.standard_normal((n_per_shell, dim))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
        radii = rad * np.sqrt(dim / 3.0) * rng.uniform(0.55, 1.25, size=(n_per_shell, 1))
        # Concentrate 60% of survey energy in leading coordinates & 40% isotropic
        probes_list.append(dirs * radii)
    probes = np.vstack(probes_list)
    lp_survey = target.log_prob_batch(probes)

    # Pick 96 diverse proto-clump seeds above cosmic background
    order = np.argsort(lp_survey)[::-1]
    seeds_idx: list[int] = []
    for idx in order:
        if not seeds_idx:
            seeds_idx.append(int(idx))
        else:
            d2 = np.sum((probes[seeds_idx] - probes[idx][None, :]) ** 2, axis=-1)
            if np.min(d2) >= 1.05**2:
                seeds_idx.append(int(idx))
        if len(seeds_idx) >= 96:
            break
    if len(seeds_idx) < 96:
        used = set(seeds_idx)
        for idx in order:
            if int(idx) not in used:
                seeds_idx.append(int(idx))
                if len(seeds_idx) >= 96:
                    break

    x = probes[seeds_idx].copy()
    # 45 steps of normalized + decaying step-size gradient ascent (96 * 45 = 4,320 calls)
    for t in range(45):
        lp_x, grad_x = target.log_prob_and_grad_batch(x)
        gnorm = np.linalg.norm(grad_x, axis=-1, keepdims=True)
        step = 0.42 * (0.955**t)
        # Normalized step crosses flat cosmic halos quickly, clipped near peak
        delta = np.where(
            gnorm * 0.08 > step,
            step * grad_x / (gnorm + 1e-12),
            0.08 * grad_x,
        )
        x = x + delta

    lp_end, grad_end = target.log_prob_and_grad_batch(x)
    gnorm_end = np.linalg.norm(grad_end, axis=-1)

    # Filter converged luminous cores (within 18 nats of brightest galaxy & small gradient)
    lp_peak = float(np.max(lp_end))
    valid = (lp_end >= lp_peak - 15.0) & (gnorm_end < 8.0)
    cand_x = x[valid] if np.any(valid) else x[np.argsort(lp_end)[-8:]]
    cand_lp = lp_end[valid] if np.any(valid) else lp_end[np.argsort(lp_end)[-8:]]

    # Greedy clustering of galaxy centers within radius 0.65
    c_order = np.argsort(cand_lp)[::-1]
    centers: list[np.ndarray] = []
    peak_lps: list[float] = []
    for idx in c_order:
        pt = cand_x[idx]
        if not centers:
            centers.append(pt.copy())
            peak_lps.append(float(cand_lp[idx]))
        else:
            dists = np.linalg.norm(np.array(centers) - pt[None, :], axis=-1)
            if np.min(dists) > 0.65:
                centers.append(pt.copy())
                peak_lps.append(float(cand_lp[idx]))

    centers_arr = np.array(centers, dtype=np.float64)
    lps_arr = np.array(peak_lps, dtype=np.float64)

    # Estimate local galaxy scale sigma_gal via 1 radial probe from brightest core
    probe_pt = centers_arr[0:1] + 0.25 * np.eye(1, dim)
    _, g_probe = target.log_prob_and_grad_batch(probe_pt)
    curv = max(abs(float(g_probe[0, 0])) / 0.25, 0.5)
    sigma_est = float(np.clip(1.0 / np.sqrt(curv), 0.18, 1.2))

    masses = np.exp(lps_arr - logsumexp(lps_arr))
    return centers_arr, masses, sigma_est


def _plummer_halo_log_prob_and_grad(
    y: np.ndarray,
    centers: np.ndarray,
    masses: np.ndarray,
    r_core: float,
    power: float = 3.5,
    r_vir: float = 7.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Softened Plummer dark-matter gravitational halo density and force (0 target calls)."""
    # Phi_k(y) = m_k * (||y - xi_k||^2 + r_core^2)^(-power/2)
    diff = y[:, None, :] - centers[None, :, :]  # (C, K, D)
    r2 = np.sum(diff**2, axis=-1) + r_core**2  # (C, K)
    log_comp = np.log(np.maximum(masses, 1e-12))[None, :] - 0.5 * power * np.log(r2)
    log_phi = logsumexp(log_comp, axis=-1)
    resp = np.exp(log_comp - log_phi[:, None])  # (C, K)

    # Grad of log_phi + weak virial confinement -0.5 * ||y||^2 / r_vir^2
    grad_phi = np.sum(resp[:, :, None] * (-power * diff / r2[:, :, None]), axis=1)
    lp = log_phi - 0.5 * np.sum(y**2, axis=-1) / (r_vir**2)
    grad = grad_phi - y / (r_vir**2)
    return lp, grad


def _dominant_tidal_lens(
    x: np.ndarray,
    centers: np.ndarray,
    masses: np.ndarray,
    r_core: float,
) -> np.ndarray:
    """Assign each state to the galaxy exerting the strongest Newtonian tidal pull."""
    diff = x[:, None, :] - centers[None, :, :]
    r2 = np.sum(diff**2, axis=-1) + r_core**2
    log_pull = np.log(np.maximum(masses, 1e-12))[None, :] - 1.5 * np.log(r2)
    return np.argmax(log_pull, axis=-1)


def run_dark_matter_sampler(
    target: object,
    dim: int,
    seed: int = 0,
) -> np.ndarray:
    """Run coupled Baryon/Dark-Halo MCMC with Householder Einstein-lensing jumps."""
    rng = np.random.default_rng(seed)

    centers, masses, sigma_est = _discover_galaxies(target, dim, rng)
    n_gal = len(centers)
    r_core = max(1.8 * sigma_est, 0.55)

    # Precompute gravitational lensing jump probabilities T_{a -> b}
    if n_gal > 1:
        d_mat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        lens_w = masses[None, :] / np.sqrt(d_mat**2 + 1.5**2)
        np.fill_diagonal(lens_w, 0.0)
        trans = lens_w / np.sum(lens_w, axis=1, keepdims=True)
        log_trans = np.log(np.maximum(trans, 1e-30))
    else:
        trans = np.ones((1, 1), dtype=np.float64)
        log_trans = np.zeros((1, 1), dtype=np.float64)

    n_chains = 8
    n_leap_baryon = 2
    eps_baryon = 0.48 * sigma_est
    n_leap_dark = 4
    eps_dark = 0.65

    rem_evals = getattr(target, "max_evals", 40_000) - getattr(target, "eval_count", 0) - 64
    calls_per_step = n_chains * (n_leap_baryon + (1 if n_gal > 1 else 0) + 1)
    total_steps = max(120, min(480, rem_evals // calls_per_step))
    n_burn = min(60, total_steps // 6)
    n_keep = total_steps - n_burn

    # Initialize Baryon chains across discovered galaxies & Dark-Matter walkers in halo
    init_ids = rng.choice(n_gal, size=n_chains, p=masses)
    x = centers[init_ids] + rng.normal(0.0, 0.8 * sigma_est, size=(n_chains, dim))
    lp_x, grad_x = target.log_prob_and_grad_batch(x)

    dark_ids = rng.choice(n_gal, size=n_chains, p=masses)
    y = centers[dark_ids] + rng.normal(0.0, r_core, size=(n_chains, dim))
    lp_dm_y, grad_dm_y = _plummer_halo_log_prob_and_grad(y, centers, masses, r_core)

    chains = np.zeros((n_chains, n_keep, dim), dtype=np.float64)

    for step in range(total_steps):
        # (1) Dark-Matter Halo HMC (0 target calls!) + Exact Baryon-Dark Replica Swap
        p_dm0 = rng.standard_normal((n_chains, dim))
        qy = y.copy()
        py = p_dm0 + 0.5 * eps_dark * grad_dm_y
        for lf in range(n_leap_dark):
            qy = qy + eps_dark * py
            lp_qy, grad_qy = _plummer_halo_log_prob_and_grad(qy, centers, masses, r_core)
            if lf < n_leap_dark - 1:
                py = py + eps_dark * grad_qy
            else:
                py = py + 0.5 * eps_dark * grad_qy
        dh_dm = (-lp_qy + 0.5 * np.sum(py**2, axis=-1)) - (-lp_dm_y + 0.5 * np.sum(p_dm0**2, axis=-1))
        acc_dm = np.log(rng.uniform(size=n_chains)) < -dh_dm
        y = np.where(acc_dm[:, None], qy, y)
        lp_dm_y = np.where(acc_dm, lp_qy, lp_dm_y)
        grad_dm_y = np.where(acc_dm[:, None], grad_qy, grad_dm_y)

        # Propose Baryon <-> Dark-Matter replica exchange (1 batch grad-eval on y)
        lp_baryon_at_y, grad_baryon_at_y = target.log_prob_and_grad_batch(y)
        lp_dm_at_x, grad_dm_at_x = _plummer_halo_log_prob_and_grad(x, centers, masses, r_core)
        log_swap = (lp_baryon_at_y + lp_dm_at_x) - (lp_x + lp_dm_y)
        do_swap = np.log(rng.uniform(size=n_chains)) < log_swap
        if np.any(do_swap):
            x_old, y_old = x.copy(), y.copy()
            lp_x_old, grad_x_old = lp_x.copy(), grad_x.copy()
            x = np.where(do_swap[:, None], y_old, x_old)
            y = np.where(do_swap[:, None], x_old, y_old)
            lp_x = np.where(do_swap, lp_baryon_at_y, lp_x_old)
            grad_x = np.where(do_swap[:, None], grad_baryon_at_y, grad_x_old)
            lp_dm_y = np.where(do_swap, lp_dm_at_x, lp_dm_y)
            grad_dm_y = np.where(do_swap[:, None], grad_dm_at_x, grad_dm_y)

        # (2) Local Baryonic HMC on p(x)
        p0 = rng.standard_normal((n_chains, dim))
        qx = x.copy()
        px = p0 + 0.5 * eps_baryon * grad_x
        for lf in range(n_leap_baryon):
            qx = qx + eps_baryon * px
            lp_qx, grad_qx = target.log_prob_and_grad_batch(qx)
            if lf < n_leap_baryon - 1:
                px = px + eps_baryon * grad_qx
            else:
                px = px + 0.5 * eps_baryon * grad_qx
        dh_x = (-lp_qx + 0.5 * np.sum(px**2, axis=-1)) - (-lp_x + 0.5 * np.sum(p0**2, axis=-1))
        acc_x = np.log(rng.uniform(size=n_chains)) < -dh_x
        x = np.where(acc_x[:, None], qx, x)
        lp_x = np.where(acc_x, lp_qx, lp_x)
        grad_x = np.where(acc_x[:, None], grad_qx, grad_x)

        # (3) Isometric Householder Einstein-Ring Gravitational-Lensing Jump
        if n_gal > 1:
            src_lens = _dominant_tidal_lens(x, centers, masses, r_core)
            dst_lens = np.array(
                [rng.choice(n_gal, p=trans[a]) for a in src_lens],
                dtype=np.int64,
            )
            axis_vec = centers[dst_lens] - centers[src_lens]  # (C, D)
            axis_norm = np.linalg.norm(axis_vec, axis=-1, keepdims=True) + 1e-12
            u_ab = axis_vec / axis_norm
            offset = x - centers[src_lens]
            # Householder reflection across inter-galaxy axis: R_ab(v) = v - 2 (u.v) u
            reflected = offset - 2.0 * np.sum(u_ab * offset, axis=-1, keepdims=True) * u_ab
            x_prop = centers[dst_lens] + reflected

            rev_lens = _dominant_tidal_lens(x_prop, centers, masses, r_core)
            reversible_ok = rev_lens == dst_lens
            lp_prop, grad_prop = target.log_prob_and_grad_batch(x_prop)

            log_hastings = log_trans[dst_lens, src_lens] - log_trans[src_lens, dst_lens]
            log_alpha = (lp_prop - lp_x) + log_hastings
            acc_lens = reversible_ok & (np.log(rng.uniform(size=n_chains)) < log_alpha)
            x = np.where(acc_lens[:, None], x_prop, x)
            lp_x = np.where(acc_lens, lp_prop, lp_x)
            grad_x = np.where(acc_lens[:, None], grad_prop, grad_x)

        if step >= n_burn:
            chains[:, step - n_burn, :] = x

    return chains
