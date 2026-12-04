"""Auction-based compute allocation MCMC for Project 75.

Multi-chain preconditioned MALA with a pilot auction that allocates extra
adaptation compute to lagging/stuck/tail-poor chains. Final aggregation uses
equal per-chain sample mass (uniform log-weights because sampling counts are
equal), so the estimator is unbiased with zero allocation bias.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _mala_step(
    target: Any,
    x: np.ndarray,
    lp: np.ndarray,
    grad: np.ndarray,
    h: np.ndarray,
    mass: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One diagonal-preconditioned MALA step for a batch of chains.

    h: (n_chains,) step sizes
    mass: (n_chains, dim) diagonal preconditioners
    """
    noise = rng.normal(size=x.shape)
    prop_mean = x + 0.5 * (h[:, None] ** 2) * (mass * grad)
    prop = prop_mean + h[:, None] * np.sqrt(mass) * noise
    lp_prop, grad_prop = target.value_and_grad_batch(prop)

    # forward/reverse log proposal densities (constants cancel for same chain mass/h)
    diff_fwd = prop - (x + 0.5 * (h[:, None] ** 2) * (mass * grad))
    diff_rev = x - (prop + 0.5 * (h[:, None] ** 2) * (mass * grad_prop))
    log_q_fwd = -0.5 * np.sum((diff_fwd * diff_fwd) / ((h[:, None] ** 2) * mass), axis=-1)
    log_q_rev = -0.5 * np.sum((diff_rev * diff_rev) / ((h[:, None] ** 2) * mass), axis=-1)

    log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)
    accept = np.log(rng.uniform(size=x.shape[0])) < np.minimum(0.0, log_alpha)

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


def run_auction_mcmc(
    target: Any,
    dim: int,
    seed: int = 0,
    n_chains: int = 8,
    pilot_steps: int = 10,
    base_adapt_steps: int = 5,
    max_extra_adapt_steps: int = 35,
    sample_steps: int = 128,
    keep_every: int = 1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run auction-allocated multi-chain preconditioned MALA.

    Auction:
      - Pilot phase gives all chains equal compute and diagnostics.
      - Each chain bids based on need: poor acceptance tuning, low movement,
        redundant/local clustering, and poor tail reach relative to the pool.
      - Extra adaptation compute is auctioned proportionally to bids.
      - Sampling uses equal kept counts per chain, so aggregation is unbiased
        (equal chain mass) with uniform log-weights.
    """
    rng = np.random.default_rng(seed)
    n_chains = int(max(4, n_chains))

    # Dispersed initialization for mode/tail coverage.
    x = rng.normal(0.0, 2.0, size=(n_chains, dim))
    for i in range(min(n_chains, dim)):
        x[i, :] = 0.0
        x[i, i] = 2.8 * (1 if i % 2 == 0 else -1)
    if n_chains > dim:
        x[dim:] = rng.normal(0.0, 3.0, size=(n_chains - dim, dim))

    lp, grad = target.value_and_grad_batch(x)

    # Per-chain diagonal mass and step size.
    mass = np.ones((n_chains, dim), dtype=np.float64)
    h = np.full(n_chains, 0.35 / np.sqrt(max(dim, 1)), dtype=np.float64)

    # ---- Pilot phase (equal compute) ----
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
        # light online step-size adaptation during pilot
        h *= np.exp(0.06 * (acc - 0.574))
        h = np.clip(h, 1e-3, 2.0)

    pilot_accept /= max(pilot_steps, 1)
    pilot_moves /= max(pilot_steps, 1)
    pilot_arr = np.stack(pilot_samples, axis=0)  # (T, C, D)

    # Mass from pilot: blend per-chain with global for stability.
    flat = pilot_arr.reshape(-1, dim)
    _, global_var = _safe_mean_var(flat)
    for c in range(n_chains):
        _, v = _safe_mean_var(pilot_arr[:, c, :])
        mass[c] = np.clip(0.5 * global_var + 0.5 * v, 1e-3, 50.0)

    # ---- Auction: compute bids (higher = needs more adaptation compute) ----
    acc_need = np.abs(pilot_accept - 0.574) / 0.574
    med_move = float(np.median(pilot_moves)) + 1e-8
    stuck_need = np.clip(1.0 - pilot_moves / med_move, 0.0, 1.0)

    spread = np.mean(np.std(pilot_arr, axis=0), axis=-1)
    med_spread = float(np.median(spread)) + 1e-8
    spread_need = np.clip(1.0 - spread / med_spread, 0.0, 1.0)

    max_norm = np.max(np.linalg.norm(pilot_arr, axis=-1), axis=0)
    med_max_norm = float(np.median(max_norm)) + 1e-8
    tail_need = np.clip(1.0 - max_norm / med_max_norm, 0.0, 1.0)

    # redundancy: chains whose mean is very close to another chain's mean
    chain_means = np.mean(pilot_arr, axis=0)
    dmat = np.linalg.norm(chain_means[:, None, :] - chain_means[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    nearest = np.min(dmat, axis=1)
    med_near = float(np.median(nearest)) + 1e-8
    redundant_need = np.clip(1.0 - nearest / med_near, 0.0, 1.0)

    bids = 0.25 * acc_need + 0.20 * stuck_need + 0.15 * spread_need + 0.20 * tail_need + 0.20 * redundant_need
    bids = np.maximum(bids, 1e-3)
    alloc = bids / np.sum(bids)

    # Auctioned extra adaptation steps per chain.
    total_extra_budget = max_extra_adapt_steps * n_chains // 2  # fixed pool
    extra = np.floor(alloc * total_extra_budget).astype(int)
    # give remainder to highest bidders
    rem = int(total_extra_budget - np.sum(extra))
    if rem > 0:
        order = np.argsort(-bids)
        for i in range(rem):
            extra[order[i % n_chains]] += 1
    extra = np.clip(extra, 0, max_extra_adapt_steps)
    adapt_steps_per_chain = base_adapt_steps + extra

    # Exploration boost for neediest chains: slightly larger step size during
    # adaptation to help escape over-represented modes / reach tails. MH correction
    # keeps the target invariant.
    rank = np.argsort(np.argsort(-bids))  # 0 = highest bid
    boost = np.where(rank < max(2, n_chains // 3), 1.25, 1.0)
    h = h * boost

    # ---- Adaptation phase (auctioned compute) ----
    max_adapt = int(np.max(adapt_steps_per_chain))
    adapt_hist: list[list[np.ndarray]] = [[] for _ in range(n_chains)]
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
            h[c] *= np.exp(0.03 * (acc[j] - 0.574))
            h[c] = float(np.clip(h[c], 1e-3, 2.0))

        if (t + 1) % 15 == 0:
            for c in active_idx:
                if len(adapt_hist[c]) >= 8:
                    arr = np.asarray(adapt_hist[c][-60:])
                    _, v = _safe_mean_var(arr)
                    mass[c] = np.clip(0.7 * mass[c] + 0.3 * v, 1e-3, 50.0)

    # Final mass refresh from adaptation history.
    for c in range(n_chains):
        if len(adapt_hist[c]) >= 8:
            arr = np.asarray(adapt_hist[c][-80:])
            _, v = _safe_mean_var(arr)
            mass[c] = np.clip(0.5 * mass[c] + 0.5 * v, 1e-3, 50.0)
    h = np.clip(h, 0.01 / np.sqrt(max(dim, 1)), 1.5)

    # ---- Sampling phase (equal compute per chain) ----
    kept: list[np.ndarray] = []
    for t in range(sample_steps):
        x, lp, grad, acc = _mala_step(target, x, lp, grad, h, mass, rng)
        # mild late adaptation of step size only (keeps chains healthy)
        if t < sample_steps // 5:
            h *= np.exp(0.01 * (acc - 0.574))
            h = np.clip(h, 0.01 / np.sqrt(max(dim, 1)), 1.5)
        if (t % keep_every) == 0:
            kept.append(x.copy())

    particles = np.concatenate(kept, axis=0)
    n_total = particles.shape[0]
    # Uniform log-weights: equal samples per chain => equal chain mass, zero
    # allocation bias. (Auction only changed adaptation compute, not sample weights.)
    log_w = np.zeros(n_total, dtype=np.float64)

    # Finite log_z_hat diagnostic (Laplace-style around empirical mean/cov).
    mean_p = np.mean(particles, axis=0)
    var_p = np.maximum(np.var(particles, axis=0), 1e-4)
    lp_mean = float(target.log_prob(mean_p))
    log_z_hat = float(lp_mean + 0.5 * np.sum(np.log(2.0 * np.pi * var_p)))

    return particles, log_w, log_z_hat
