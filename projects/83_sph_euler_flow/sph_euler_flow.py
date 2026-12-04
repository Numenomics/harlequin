"""Baseline solver for Project 83: SPH Euler Flow (T3, MCMC Stream).

Baseline: Standard Stein Variational Gradient Descent (SVGD) with strictly
128 particles and <= 300 gradient steps on ill-conditioned targets.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def run_sph_euler_flow(
    target: Any,
    dim: int,
    seed: int = 0,
    n_particles: int = 128,
    n_steps: int = 120,
    lr: float = 0.08,
) -> np.ndarray:
    """Run SVGD with 128 particles and <= 300 gradient steps."""
    if n_particles != 128:
        raise ValueError("Hard gate requires strictly 128 particles.")
    if n_steps > 300:
        raise ValueError("Hard gate requires <= 300 gradient steps.")

    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_particles, dim))

    # Adagrad-style accumulator for stable SVGD steps
    hist_sq = np.zeros_like(x)
    eps = 1e-6

    for _ in range(n_steps):
        _, grad_lp = target.value_and_grad_batch(x)

        diff = x[:, None, :] - x[None, :, :]  # (N, N, D)
        sq_dist = np.sum(diff * diff, axis=-1)  # (N, N)
        med = float(np.median(sq_dist))
        h = max(med / np.log(n_particles + 1.0), 1e-4)

        k = np.exp(-sq_dist / h)  # (N, N)
        # grad_{x_i} k(x_i, x_j) = -(2/h) * k_ij * (x_i - x_j)
        # SVGD repulsion term: sum_i grad_{x_i} k(x_i, x_j) = (2/h) * sum_i k_ij * (x_j - x_i)
        k_grad = k @ grad_lp
        repulsive = (2.0 / h) * np.sum(k[:, :, None] * (-diff), axis=0)
        phi = (k_grad + repulsive) / n_particles

        hist_sq = 0.9 * hist_sq + 0.1 * (phi * phi)
        x = x + lr * phi / (np.sqrt(hist_sq) + eps)

    return x
