"""Baseline solver for Project 85: Fleming-Viot (T2, Weighted Particles).

Baseline: Parallel MALA chains initialized from a broad prior on brutally
separated multimodal targets with matched total gradient budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def run_fleming_viot(
    target: Any,
    dim: int,
    seed: int = 0,
    n_chains: int = 16,
    n_steps: int = 120,
    burnin: int = 30,
    step_size: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run parallel MALA chains and return (particles, log_w, log_z_hat)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 2.2, size=(n_chains, dim))
    lp, grad = target.value_and_grad_batch(x)

    h = float(step_size) / np.sqrt(max(dim, 1))
    h2 = 0.5 * h * h
    kept: list[np.ndarray] = []

    for step in range(n_steps):
        prop = x + h2 * grad + h * rng.normal(size=(n_chains, dim))
        lp_prop, grad_prop = target.value_and_grad_batch(prop)

        diff_fwd = prop - (x + h2 * grad)
        diff_rev = x - (prop + h2 * grad_prop)
        log_q_fwd = -0.5 * np.sum(diff_fwd * diff_fwd, axis=-1) / (h * h)
        log_q_rev = -0.5 * np.sum(diff_rev * diff_rev, axis=-1) / (h * h)

        log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)
        accept = np.log(rng.uniform(size=n_chains)) < np.minimum(0.0, log_alpha)

        x = np.where(accept[:, None], prop, x)
        lp = np.where(accept, lp_prop, lp)
        grad = np.where(accept[:, None], grad_prop, grad)

        if step >= burnin:
            kept.append(x.copy())

    particles = np.concatenate(kept, axis=0)
    log_w = np.zeros(particles.shape[0], dtype=np.float64)
    log_z_hat = 0.0
    return particles, log_w, log_z_hat
