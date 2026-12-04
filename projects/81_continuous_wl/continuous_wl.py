"""Baseline solver for Project 81: Continuous Wang-Landau (T2, Weighted Particles).

Baseline: 1D flat-histogram Wang-Landau with a frozen g_hat(E) phase and exact
importance reweighting w ~ exp(log_p(x) + log_g_hat(U(x))) on [-L, L]^D.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp


def run_continuous_wl(
    target: Any,
    dim: int,
    seed: int = 0,
    n_bins: int = 24,
    n_adapt: int = 800,
    n_frozen: int = 1200,
    step_size: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run 1D Wang-Landau (adaptive + frozen g_hat phase) on [-L, L]^D."""
    rng = np.random.default_rng(seed)
    box_l = float(target.box_limit)

    # Estimate energy range from quick uniform probe
    probe = rng.uniform(-box_l, box_l, size=(200, dim))
    probe_u = -target.log_prob_batch(probe)
    e_min = float(np.min(probe_u)) - 2.0
    e_max = float(np.percentile(probe_u, 90)) + 2.0
    edges = np.linspace(e_min, e_max, n_bins + 1)

    def bin_idx(u: float) -> int:
        return int(np.clip(np.searchsorted(edges, u, side="right") - 1, 0, n_bins - 1))

    log_g = np.zeros(n_bins, dtype=np.float64)
    f_mod = 0.5

    x = rng.uniform(-box_l, box_l, size=dim)
    u = -float(target.log_prob(x))
    b = bin_idx(u)

    # Phase 1: Adaptive Wang-Landau to learn flat-histogram log_g(E)
    for t in range(n_adapt):
        prop = x + step_size * rng.normal(size=dim)
        if np.all(np.abs(prop) <= box_l):
            u_prop = -float(target.log_prob(prop))
            b_prop = bin_idx(u_prop)
            if np.log(rng.uniform()) < min(0.0, log_g[b] - log_g[b_prop]):
                x, u, b = prop, u_prop, b_prop
        log_g[b] += f_mod
        if (t + 1) % 200 == 0:
            f_mod *= 0.5
    log_g -= np.mean(log_g)

    # Phase 2: Frozen g_hat(E) unbiased sampling + importance reweighting
    particles = np.zeros((n_frozen, dim), dtype=np.float64)
    u_vals = np.zeros(n_frozen, dtype=np.float64)
    b_vals = np.zeros(n_frozen, dtype=np.int64)

    for t in range(n_frozen):
        prop = x + step_size * rng.normal(size=dim)
        if np.all(np.abs(prop) <= box_l):
            u_prop = -float(target.log_prob(prop))
            b_prop = bin_idx(u_prop)
            if np.log(rng.uniform()) < min(0.0, log_g[b] - log_g[b_prop]):
                x, u, b = prop, u_prop, b_prop
        particles[t] = x
        u_vals[t] = u
        b_vals[t] = b

    # Exact importance weights w(x) propto exp(-U(x)) * g_hat(E(x))
    log_w = -u_vals + log_g[b_vals]
    # Unbiased log_Z estimate on [-L, L]^D: Z = Vol * E_{pi_WL}[exp(-U) * g_hat] / E_{pi_WL}[g_hat]...
    # Wait: pi_WL(x) = g_hat(x)^{-1} / Z_WL, where Z_WL = int_{box} g_hat(x)^{-1} dx.
    # Better yet: draw from uniform mixture or use harmonic-free self-normalized:
    # Since int_{box} 1 dx = Vol, E_{pi_WL}[g_hat(x)] = Vol / Z_WL => Z_WL = Vol / E_{pi_WL}[g_hat(x)].
    # Thus Z_target = Z_WL * E_{pi_WL}[exp(-U) * g_hat] = Vol * E_{pi_WL}[exp(-U)*g_hat] / E_{pi_WL}[g_hat].
    log_vol = dim * np.log(2.0 * box_l)
    log_z_hat = float(log_vol + logsumexp(log_w) - logsumexp(log_g[b_vals]))
    return particles, log_w, log_z_hat
