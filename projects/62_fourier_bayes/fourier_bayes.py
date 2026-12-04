"""Literature baseline for Project 62: Fourier / Intractable Convolution Bayes.

Simple ABC rejection / summary-statistic distance estimator using only
simulator calls (zero closed-form likelihood access).
"""

from __future__ import annotations

import numpy as np


def _summarize(y: np.ndarray) -> np.ndarray:
    """Robust location/scale summary statistics (median and IQR)."""
    med = np.median(y, axis=-2)
    iqr = np.quantile(y, 0.75, axis=-2) - np.quantile(y, 0.25, axis=-2)
    return np.concatenate([med, iqr], axis=-1)


def estimate_fourier_bayes(target, seed: int = 0) -> dict[str, np.ndarray]:
    """Estimate posterior mean and variance via ABC rejection on robust summaries."""
    rng = np.random.default_rng(seed)
    n_prop = 2500
    k_accept = 125

    thetas = target.prior_sample(n_prop, rng)
    y_sim = target.simulate(thetas, rng)

    s_obs = _summarize(target.y_obs)
    s_sim = _summarize(y_sim)
    scale = np.maximum(np.std(s_sim, axis=0), 1e-3)
    dists = np.linalg.norm((s_sim - s_obs[None, :]) / scale[None, :], axis=-1)

    idx = np.argpartition(dists, k_accept)[:k_accept]
    acc = thetas[idx]
    return {
        "mean": np.mean(acc, axis=0),
        "var": np.maximum(np.var(acc, axis=0, ddof=1), 1e-6),
    }
