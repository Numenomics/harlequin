"""Continuous Wang-Landau solver for Project 81 (T2, Weighted Particles).

Genuine continuous flat-histogram sampler:
- shared continuous (piecewise-linear) log density-of-states g_hat(E)
- parallel multi-walker exploration with local random-walk + global/reflection jumps
- 1/t Wang-Landau adaptation schedule
- strictly frozen g_hat production phase with exact MH targeting exp(-g_hat(E(x)))
- exact self-normalized importance reweighting for log_Z and moments
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp


def _interp_log_g(u: float, grid: np.ndarray, log_g: np.ndarray) -> float:
    """Continuous piecewise-linear interpolation of log_g over energy grid."""
    if u <= grid[0]:
        return float(log_g[0])
    if u >= grid[-1]:
        return float(log_g[-1])
    # uniform grid
    n = len(grid) - 1
    t = (u - grid[0]) / (grid[-1] - grid[0]) * n
    i = int(t)
    if i >= n:
        i = n - 1
        t = float(n)
    frac = t - i
    return float((1.0 - frac) * log_g[i] + frac * log_g[i + 1])


def _interp_log_g_arr(u: np.ndarray, grid: np.ndarray, log_g: np.ndarray) -> np.ndarray:
    """Vectorized piecewise-linear interpolation."""
    n = len(grid) - 1
    t = (u - grid[0]) / (grid[-1] - grid[0]) * n
    t = np.clip(t, 0.0, float(n))
    i = np.floor(t).astype(np.int64)
    i = np.clip(i, 0, n - 1)
    frac = t - i
    # handle upper edge
    i2 = np.clip(i + 1, 0, n)
    return (1.0 - frac) * log_g[i] + frac * log_g[i2]


def _bin_idx(u: float, e_min: float, e_max: float, n_bins: int) -> int:
    t = (u - e_min) / (e_max - e_min) * n_bins
    return int(np.clip(int(t), 0, n_bins - 1))


def run_continuous_wl(
    target: Any,
    dim: int,
    seed: int = 0,
    n_bins: int = 48,
    n_adapt: int = 1200,
    n_frozen: int = 2400,
    step_size: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run continuous Wang-Landau (adaptive + frozen g_hat phase) on [-L, L]^D."""
    rng = np.random.default_rng(seed)
    box_l = float(target.box_limit)

    n_walkers = 4
    # Total budget awareness: probe + walkers*(adapt+frozen) must fit target.max_evals.
    # Keep conservative.
    probe_n = 256
    adapt_steps = n_adapt
    frozen_steps = n_frozen

    # Probe energy range and locate diverse starts.
    probe = rng.uniform(-box_l, box_l, size=(probe_n, dim))
    probe_u = -target.log_prob_batch(probe)

    # Local refinement from best probe points to discover deep-well energies.
    best_idx = np.argsort(probe_u)[: min(8, len(probe_u))]
    for idx in best_idx:
        x_ref = probe[idx].copy()
        u_ref = float(probe_u[idx])
        for _ in range(25):
            step = 0.25 * rng.normal(size=dim)
            x_try = np.clip(x_ref + step, -box_l, box_l)
            u_try = -float(target.log_prob(x_try))
            if np.isfinite(u_try) and u_try < u_ref:
                x_ref, u_ref = x_try, u_try
        # store refined point back (for initialization diversity)
        probe[idx] = x_ref
        probe_u[idx] = u_ref

    # widen range to cover deep wells and tails seen
    e_min = float(np.min(probe_u)) - 8.0
    e_max = float(np.max(probe_u)) + 4.0
    if not np.isfinite(e_min) or not np.isfinite(e_max) or e_max <= e_min:
        e_min, e_max = -20.0, 20.0

    grid = np.linspace(e_min, e_max, n_bins + 1)  # bin edges / interpolation nodes
    # continuous g_hat represented as values at bin centers for interpolation
    centers = 0.5 * (grid[:-1] + grid[1:])
    log_g = np.zeros(n_bins, dtype=np.float64)
    hist = np.zeros(n_bins, dtype=np.int64)

    # Initialize walkers: mix of probe bests and uniform points for coverage.
    order = np.argsort(probe_u)
    xs = np.empty((n_walkers, dim), dtype=np.float64)
    us = np.empty(n_walkers, dtype=np.float64)
    for k in range(n_walkers):
        if k < min(n_walkers, 4):
            # diverse low-energy starts from probe quantiles
            idx = order[int(k * (len(order) - 1) / max(1, min(n_walkers, 4) - 1))]
            xs[k] = probe[idx]
            us[k] = probe_u[idx]
        else:
            xs[k] = rng.uniform(-box_l, box_l, size=dim)
            us[k] = -float(target.log_prob(xs[k]))

    def log_g_at(u: float) -> float:
        return _interp_log_g(u, centers, log_g)

    def propose(x: np.ndarray) -> np.ndarray:
        r = rng.uniform()
        if r < 0.60:
            # local random walk
            scale = step_size * (0.5 + 0.9 * rng.uniform())
            return x + scale * rng.normal(size=dim)
        elif r < 0.78:
            # medium/large random walk for inter-well moves
            scale = step_size * (2.0 + 2.0 * rng.uniform())
            return x + scale * rng.normal(size=dim)
        elif r < 0.90:
            # global jump in box
            return rng.uniform(-box_l, box_l, size=dim)
        else:
            # reflection / sign-flip proposal (global geometry move)
            y = x.copy()
            # reflect a random subset of coordinates
            mask = rng.uniform(size=dim) < 0.5
            y[mask] = -y[mask]
            y += 0.25 * rng.normal(size=dim)
            return y

    # Phase 1: Adaptive continuous Wang-Landau with 1/t schedule.
    # Start with flatness-driven WL then switch to 1/t.
    f_mod = 1.0
    flat_checks = 0
    t_total = 0
    switch_1t = False
    min_f = 1e-4

    for step in range(adapt_steps):
        for k in range(n_walkers):
            x = xs[k]
            u = us[k]
            prop = propose(x)
            if np.all(np.abs(prop) <= box_l):
                u_prop = -float(target.log_prob(prop))
                if np.isfinite(u_prop):
                    lu = log_g_at(u)
                    lp = log_g_at(u_prop)
                    # target pi(x) ∝ 1/g_hat(E(x)) => accept min(1, g_hat(u)/g_hat(u_prop))
                    if np.log(rng.uniform()) < min(0.0, lu - lp):
                        xs[k], us[k] = prop, u_prop
                        x, u = prop, u_prop
            b = _bin_idx(u, e_min, e_max, n_bins)
            # update continuous g_hat at nearest center (grid point); interpolation makes it continuous
            log_g[b] += f_mod
            hist[b] += 1
            t_total += 1

        # occasional replica-style swap between random walkers (symmetric, same target)
        if n_walkers > 1 and (step + 1) % 5 == 0:
            i = int(rng.integers(0, n_walkers))
            j = int(rng.integers(0, n_walkers - 1))
            if j >= i:
                j += 1
            # both sample same frozen? during adaptation g_hat changes; still a useful heuristic swap.
            # Use MH with current g_hat to preserve detailed balance wrt current target.
            li = log_g_at(us[i])
            lj = log_g_at(us[j])
            # swapping states: accept with prob min(1, g_hat(ui)/g_hat(uj) * g_hat(uj)/g_hat(ui)) = 1
            # so always accept for same target.
            xs[i], xs[j] = xs[j].copy(), xs[i].copy()
            us[i], us[j] = us[j], us[i]

        # schedule update
        if not switch_1t:
            if (step + 1) % 50 == 0:
                # flatness criterion
                m = hist[hist > 0]
                if len(m) > 0 and (m.min() >= 0.5 * m.mean()):
                    f_mod *= 0.5
                    hist[:] = 0
                    flat_checks += 1
                    if f_mod <= 0.05:
                        switch_1t = True
                        # set t counter for 1/t phase for continuity: f = n_bins / t_1t
                        t_total_1t = max(1, int(float(n_bins) / max(f_mod, 1e-8)))
        else:
            # 1/t schedule
            t_total_1t += n_walkers
            f_mod = max(min_f, float(n_bins) / float(t_total_1t))

    # Normalize log_g for numerical stability (does not change pi_WL or weights)
    log_g = log_g - np.max(log_g)

    # Freeze g_hat(E): no more updates to log_g.
    frozen_log_g = log_g.copy()
    frozen_centers = centers.copy()

    def frozen_log_g_at(u: float) -> float:
        return _interp_log_g(u, frozen_centers, frozen_log_g)

    # Phase 2: Frozen production sampling from pi(x) ∝ exp(-frozen_log_g(E(x))).
    total_samples = frozen_steps
    particles = np.zeros((total_samples, dim), dtype=np.float64)
    u_vals = np.zeros(total_samples, dtype=np.float64)

    # Continue walkers from adapted positions; re-sample some uniformly for robustness.
    for k in range(n_walkers):
        if rng.uniform() < 0.15:
            xs[k] = rng.uniform(-box_l, box_l, size=dim)
            us[k] = -float(target.log_prob(xs[k]))

    sample_idx = 0
    step = 0
    while sample_idx < total_samples:
        for k in range(n_walkers):
            x = xs[k]
            u = us[k]
            prop = propose(x)
            if np.all(np.abs(prop) <= box_l):
                u_prop = -float(target.log_prob(prop))
                if np.isfinite(u_prop):
                    lu = frozen_log_g_at(u)
                    lp = frozen_log_g_at(u_prop)
                    if np.log(rng.uniform()) < min(0.0, lu - lp):
                        xs[k], us[k] = prop, u_prop
                        x, u = prop, u_prop

            if sample_idx < total_samples:
                particles[sample_idx] = xs[k]
                u_vals[sample_idx] = us[k]
                sample_idx += 1
                if sample_idx >= total_samples:
                    break

        # occasional symmetric swap (same frozen target => always accepted)
        if n_walkers > 1 and (step + 1) % 5 == 0:
            i = int(rng.integers(0, n_walkers))
            j = int(rng.integers(0, n_walkers - 1))
            if j >= i:
                j += 1
            xs[i], xs[j] = xs[j].copy(), xs[i].copy()
            us[i], us[j] = us[j], us[i]
        step += 1

    # Exact importance weights: w(x) ∝ p(x) / pi_WL(x) ∝ exp(-U(x)) * g_hat(E(x)).
    # pi_WL(x) = 1/g_hat(E(x)) / Z_WL, Z_WL = ∫_box 1/g_hat(E(x)) dx.
    # Z = ∫_box p(x) dx = Z_WL * E_pi[p(x)*g_hat(E(x))] = Vol * E_pi[p*g_hat] / E_pi[g_hat].
    log_g_vals = _interp_log_g_arr(u_vals, frozen_centers, frozen_log_g)
    log_w = -u_vals + log_g_vals

    log_vol = dim * np.log(2.0 * box_l)
    log_z_hat = float(log_vol + logsumexp(log_w) - logsumexp(log_g_vals))

    return particles, log_w, log_z_hat
