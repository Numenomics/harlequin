"""Baseline solver for Project 82: Laguerre SDOT (T2, Tractable Density).

Baseline: Equal-weight k-means Voronoi mixture importance sampling on
non-convex and multimodal 4D-10D targets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp


def fit_and_sample_laguerre_sdot(
    target: Any,
    dim: int,
    seed: int = 0,
    n_cells: int = 8,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit equal-weight k-means Voronoi Gaussian mixture and return (samples, exact_log_q)."""
    rng = np.random.default_rng(seed)

    # Seed particles via short MALA/Langevin warm-up
    n_init = 64
    x = rng.normal(0.0, 1.5, size=(n_init, dim))
    h = 0.25 / np.sqrt(max(dim, 1))
    for _ in range(12):
        _, g = target.value_and_grad_batch(x)
        x = x + 0.5 * h * h * g + h * rng.normal(size=(n_init, dim))

    # K-means clustering to form Voronoi cells
    centers = x[rng.choice(n_init, size=n_cells, replace=False)].copy()
    for _ in range(10):
        dists = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=-1)
        for k in range(n_cells):
            mask = assign == k
            if np.any(mask):
                centers[k] = np.mean(x[mask], axis=0)

    scales = np.zeros((n_cells, dim), dtype=np.float64)
    dists = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    assign = np.argmin(dists, axis=-1)
    for k in range(n_cells):
        mask = assign == k
        if np.sum(mask) >= 3:
            scales[k] = np.clip(np.std(x[mask], axis=0), 0.35, 2.5)
        else:
            scales[k] = 1.0

    # Equal-weight mixture
    log_weights = np.full(n_cells, -np.log(n_cells), dtype=np.float64)
    comp_idx = rng.integers(0, n_cells, size=n_samples)
    samples = centers[comp_idx] + scales[comp_idx] * rng.normal(size=(n_samples, dim))

    diff = samples[:, None, :] - centers[None, :, :]
    inv_var = 1.0 / (scales[None, :, :] ** 2)
    log_det = np.sum(np.log(scales), axis=-1)[None, :]
    log_comp = (
        -0.5 * np.sum(diff * diff * inv_var, axis=-1)
        - log_det
        - 0.5 * dim * np.log(2.0 * np.pi)
        + log_weights[None, :]
    )
    log_q = logsumexp(log_comp, axis=-1)
    return samples, log_q
