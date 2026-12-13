"""Auction-based compute allocation MCMC for Project 75.

Multi-chain preconditioned MALA with a two-stage need-based compute auction:
  1. Pilot + Adaptation Auction: chains bid on poor acceptance tuning, low
     movement, low spread, weak tail reach, and spatial redundancy. Extra
     adaptation steps are allocated proportionally to bids; step sizes ``h``
     and diagonal preconditioners ``mass`` are strictly frozen before sampling.
  2. Sampling Auction + Horvitz-Thompson Aggregation: using frozen adaptation
     diagnostics, the auction allocates unequal sampling step counts ``N_c``
     across chains (more steps to harder/under-represented/tail-exploring
     chains). Each particle from chain ``c`` receives log-weight ``-log(N_c)``
     so every chain contributes equal expected mass with zero allocation bias.
  3. Defensive Mixture IS Evidence: ``log_z_hat`` is computed via importance
     sampling against a heavy-tailed Student-t mixture combining the per-chain
     adaptation components with one pooled global component.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import gammaln, logsumexp


def _mala_step(
    target: Any,
    x: np.ndarray,
    lp: np.ndarray,
    grad: np.ndarray,
    h: np.ndarray,
    mass: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One diagonal-preconditioned MALA step for a batch of chains."""
    noise = rng.normal(size=x.shape)
    prop_mean = x + 0.5 * (h[:, None] ** 2) * (mass * grad)
    prop = prop_mean + h[:, None] * np.sqrt(mass) * noise
    lp_prop, grad_prop = target.value_and_grad_batch(prop)

    diff_fwd = prop - prop_mean
    diff_rev = x - (prop + 0.5 * (h[:, None] ** 2) * (mass * grad_prop))
    var = (h[:, None] ** 2) * mass
    log_q_fwd = -0.5 * np.sum((diff_fwd * diff_fwd) / var, axis=-1)
    log_q_rev = -0.5 * np.sum((diff_rev * diff_rev) / var, axis=-1)

    log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)
    accept = np.log(np.maximum(rng.uniform(size=x.shape[0]), 1e-300)) < np.minimum(0.0, log_alpha)

    x_new = np.where(accept[:, None], prop, x)
    lp_new = np.where(accept, lp_prop, lp)
    grad_new = np.where(accept[:, None], grad_prop, grad)
    return x_new, lp_new, grad_new, accept.astype(np.float64)


def _safe_mean_var(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(samples, axis=0)
    if samples.shape[0] < 2:
        return mean, np.ones_like(mean)
    var = np.var(samples, axis=0)
    var = np.where(np.isfinite(var) & (var > 1e-4), var, 1.0)
    return mean, var


def _student_t_mix_logpdf(
    x: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    df: float = 5.0,
) -> np.ndarray:
    """Log density of an equal-weight mixture of diagonal-scale multivariate Student-t."""
    k, d = means.shape
    const = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * np.log(df * np.pi)
    log_det_half = np.sum(np.log(scales), axis=-1)  # (K,)
    diff = (x[:, None, :] - means[None, :, :]) / scales[None, :, :]  # (N, K, D)
    maha = np.sum(diff * diff, axis=-1)  # (N, K)
    log_comp = const - log_det_half[None, :] - 0.5 * (df + d) * np.log1p(maha / df)
    return logsumexp(log_comp, axis=-1) - np.log(k)


def _importance_log_z(
    target: Any,
    particles: np.ndarray,
    log_w: np.ndarray,
    chain_means: np.ndarray,
    chain_scales: np.ndarray,
    rng: np.random.Generator,
    n_is_draws: int = 96,
    df: float = 5.0,
) -> float:
    """Unbiased-for-Z defensive Student-t mixture importance-sampling log Z estimate."""
    w = np.exp(log_w - logsumexp(log_w))
    g_mean = np.average(particles, axis=0, weights=w)
    g_var = np.average((particles - g_mean) ** 2, axis=0, weights=w)
    g_scale = np.sqrt(np.clip(g_var * ((df - 2.0) / df), 0.10, 50.0))

    # Defensive mixture: per-chain components plus one global pooled component.
    means = np.vstack([chain_means, g_mean[None, :]])
    scales = np.vstack([chain_scales, g_scale[None, :]])
    k, d = means.shape

    comp = rng.integers(0, k, size=n_is_draws)
    chi2 = rng.chisquare(df, size=(n_is_draws, 1))
    z_prop = means[comp] + (rng.normal(size=(n_is_draws, d)) / np.sqrt(chi2 / df)) * scales[comp]

    lp_prop = np.asarray(target.log_prob_batch(z_prop), dtype=np.float64)
    lq_prop = _student_t_mix_logpdf(z_prop, means, scales, df=df)
    return float(logsumexp(lp_prop - lq_prop) - np.log(n_is_draws))


def run_auction_mcmc(
    target: Any,
    dim: int,
    seed: int = 0,
    n_chains: int = 8,
    pilot_steps: int = 10,
    base_adapt_steps: int = 6,
    max_extra_adapt_steps: int = 30,
    mean_sample_steps: int = 220,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run auction-allocated multi-chain preconditioned MALA with weighted particles."""
    rng = np.random.default_rng(seed)
    n_chains = int(max(4, n_chains))

    # Dispersed initialization for mode and tail coverage.
    x = rng.normal(0.0, 2.0, size=(n_chains, dim))
    for i in range(min(n_chains, dim)):
        x[i, :] = 0.0
        x[i, i] = 2.8 * (1 if i % 2 == 0 else -1)
    if n_chains > dim:
        x[dim:] = rng.normal(0.0, 3.0, size=(n_chains - dim, dim))

    lp, grad = target.value_and_grad_batch(x)

    mass = np.ones((n_chains, dim), dtype=np.float64)
    h = np.full(n_chains, 0.35 / np.sqrt(max(dim, 1)), dtype=np.float64)

    # ---- Stage 1: Pilot phase (equal compute) ----
    pilot_samples: list[np.ndarray] = []
    pilot_accept = np.zeros(n_chains, dtype=np.float64)
    pilot_moves = np.zeros(n_chains, dtype=np.float64)
    prev_x = x.copy()
    for _ in range(pilot_steps):
        x, lp, grad, acc = _mala_step(target, x, lp, grad, h, mass, rng)
        pilot_accept += acc
        pilot_moves += np.linalg.norm(x - prev_x, axis=-1)
        prev_x = x.copy()
        pilot_samples.append(x.copy())
        h *= np.exp(0.06 * (acc - 0.574))
        h = np.clip(h, 1e-3, 2.0)

    pilot_accept /= max(pilot_steps, 1)
    pilot_moves /= max(pilot_steps, 1)
    pilot_arr = np.stack(pilot_samples, axis=0)  # (T, C, D)

    flat = pilot_arr.reshape(-1, dim)
    _, global_var = _safe_mean_var(flat)
    for c in range(n_chains):
        _, v = _safe_mean_var(pilot_arr[:, c, :])
        mass[c] = np.clip(0.5 * global_var + 0.5 * v, 1e-3, 50.0)

    # ---- Stage 2: Adaptation auction ----
    acc_need = np.abs(pilot_accept - 0.574) / 0.574
    med_move = float(np.median(pilot_moves)) + 1e-8
    stuck_need = np.clip(1.0 - pilot_moves / med_move, 0.0, 1.0)

    spread = np.mean(np.std(pilot_arr, axis=0), axis=-1)
    med_spread = float(np.median(spread)) + 1e-8
    spread_need = np.clip(1.0 - spread / med_spread, 0.0, 1.0)

    max_norm = np.max(np.linalg.norm(pilot_arr, axis=-1), axis=0)
    med_max_norm = float(np.median(max_norm)) + 1e-8
    tail_need = np.clip(1.0 - max_norm / med_max_norm, 0.0, 1.0)

    chain_means = np.mean(pilot_arr, axis=0)
    dmat = np.linalg.norm(chain_means[:, None, :] - chain_means[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    nearest = np.min(dmat, axis=1)
    med_near = float(np.median(nearest)) + 1e-8
    redundant_need = np.clip(1.0 - nearest / med_near, 0.0, 1.0)

    bids = 0.25 * acc_need + 0.20 * stuck_need + 0.15 * spread_need + 0.20 * tail_need + 0.20 * redundant_need
    bids = np.maximum(bids, 1e-3)
    alloc = bids / np.sum(bids)

    total_extra_budget = max_extra_adapt_steps * n_chains // 2
    extra = np.floor(alloc * total_extra_budget).astype(int)
    rem = int(total_extra_budget - np.sum(extra))
    if rem > 0:
        order = np.argsort(-bids)
        for i in range(rem):
            extra[order[i % n_chains]] += 1
    extra = np.clip(extra, 0, max_extra_adapt_steps)
    adapt_steps_per_chain = base_adapt_steps + extra

    rank = np.argsort(np.argsort(-bids))
    boost = np.where(rank < max(2, n_chains // 3), 1.20, 1.0)
    h = h * boost

    # ---- Adaptation phase (auctioned compute; ends before sampling) ----
    max_adapt = int(np.max(adapt_steps_per_chain))
    adapt_hist: list[list[np.ndarray]] = [[] for _ in range(n_chains)]
    adapt_acc_sum = np.zeros(n_chains, dtype=np.float64)
    adapt_acc_cnt = np.zeros(n_chains, dtype=np.float64)
    for t in range(max_adapt):
        active_idx = np.where(t < adapt_steps_per_chain)[0]
        if active_idx.size == 0:
            break
        xa, lpa, grada, acc = _mala_step(
            target, x[active_idx], lp[active_idx], grad[active_idx], h[active_idx], mass[active_idx], rng
        )
        x[active_idx] = xa
        lp[active_idx] = lpa
        grad[active_idx] = grada

        for j, c in enumerate(active_idx):
            adapt_hist[c].append(x[c].copy())
            adapt_acc_sum[c] += acc[j]
            adapt_acc_cnt[c] += 1.0
            h[c] *= np.exp(0.03 * (acc[j] - 0.574))
            h[c] = float(np.clip(h[c], 1e-3, 2.0))

        if (t + 1) % 12 == 0:
            for c in active_idx:
                if len(adapt_hist[c]) >= 6:
                    arr = np.asarray(adapt_hist[c][-60:])
                    _, v = _safe_mean_var(arr)
                    mass[c] = np.clip(0.7 * mass[c] + 0.3 * v, 1e-3, 50.0)

    # Freeze mass and step size strictly before kept sampling begins.
    post_means = np.empty((n_chains, dim), dtype=np.float64)
    post_vars = np.empty((n_chains, dim), dtype=np.float64)
    post_radii = np.empty(n_chains, dtype=np.float64)
    for c in range(n_chains):
        arr = np.asarray(adapt_hist[c][-80:]) if len(adapt_hist[c]) >= 4 else pilot_arr[:, c, :]
        m_c, v_c = _safe_mean_var(arr)
        mass[c] = np.clip(0.5 * mass[c] + 0.5 * v_c, 1e-3, 50.0)
        post_means[c] = m_c
        post_vars[c] = v_c
        post_radii[c] = float(np.mean(np.linalg.norm(arr, axis=-1)))
    h = np.clip(h, 0.01 / np.sqrt(max(dim, 1)), 1.5)

    # ---- Stage 3: Sampling-phase compute auction (determined strictly from burn-in) ----
    # Chains that are more isolated (under-represented mode) or have higher tail
    # radius or lower adaptation acceptance bid for more sampling steps N_c.
    dmat_post = np.linalg.norm(post_means[:, None, :] - post_means[None, :, :], axis=-1)
    np.fill_diagonal(dmat_post, np.inf)
    iso = np.min(dmat_post, axis=1)
    iso_score = iso / (float(np.mean(iso)) + 1e-8)
    rad_score = post_radii / (float(np.mean(post_radii)) + 1e-8)
    acc_rate = adapt_acc_sum / np.maximum(adapt_acc_cnt, 1.0)
    slow_score = np.clip(1.0 - acc_rate, 0.1, 1.0)

    samp_bids = 0.50 * iso_score + 0.30 * rad_score + 0.20 * slow_score
    # Keep allocation bounded in [0.75, 1.30] of mean_sample_steps so Horvitz-Thompson
    # weights remain well-conditioned while still shifting real sampling compute.
    total_sample_budget = mean_sample_steps * n_chains
    base_n = int(round(0.75 * mean_sample_steps))
    pool_n = total_sample_budget - base_n * n_chains
    samp_alloc = samp_bids / np.sum(samp_bids)
    extra_n = np.floor(samp_alloc * pool_n).astype(int)
    rem_n = int(pool_n - np.sum(extra_n))
    if rem_n > 0:
        order_n = np.argsort(-samp_bids)
        for i in range(rem_n):
            extra_n[order_n[i % n_chains]] += 1
    sample_steps_per_chain = base_n + extra_n

    # ---- Frozen-kernel sampling phase (zero adaptation during kept draws) ----
    max_samp = int(np.max(sample_steps_per_chain))
    kept_x: list[np.ndarray] = []
    kept_lw: list[np.ndarray] = []
    chain_log_w = -np.log(sample_steps_per_chain.astype(np.float64))

    for t in range(max_samp):
        active_idx = np.where(t < sample_steps_per_chain)[0]
        if active_idx.size == 0:
            break
        xa, lpa, grada, _ = _mala_step(
            target, x[active_idx], lp[active_idx], grad[active_idx], h[active_idx], mass[active_idx], rng
        )
        x[active_idx] = xa
        lp[active_idx] = lpa
        grad[active_idx] = grada
        kept_x.append(xa.copy())
        kept_lw.append(chain_log_w[active_idx])

    particles = np.concatenate(kept_x, axis=0)
    log_w = np.concatenate(kept_lw, axis=0)

    # Fit defensive Student-t mixture proposal from burn-in/adaptation moments
    # plus global pooled moments for unbiased-for-Z importance sampling log_z_hat.
    is_df = 5.0
    var_floor = np.maximum(0.35 * global_var, 0.15)
    is_scales = np.sqrt(np.clip(np.maximum(post_vars, var_floor[None, :]) * ((is_df - 2.0) / is_df), 0.15, 50.0))

    log_z_hat = _importance_log_z(
        target, particles, log_w, post_means, is_scales, rng, n_is_draws=96, df=is_df
    )

    return particles, log_w, log_z_hat
