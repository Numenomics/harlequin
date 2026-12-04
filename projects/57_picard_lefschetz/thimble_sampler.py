"""Literature baseline for Project 57: Picard-Lefschetz Thimble Sampling.

Standard real-space Gaussian Importance Sampling for oscillatory complex-action
integrals Z = int exp(-S(x)) dx.
"""

from __future__ import annotations

import numpy as np


def sample_thimble(target, seed: int = 0) -> dict:
    """Estimate Z = int exp(-S(x)) dx using real-space Gaussian IS."""
    dim = int(target.dim)
    rng = np.random.default_rng(seed)
    n_samples = 4096
    sigma = 1.0

    x = rng.normal(0.0, sigma, size=(n_samples, dim))
    log_q = -0.5 * np.sum((x / sigma) ** 2, axis=-1) - dim * np.log(sigma * np.sqrt(2.0 * np.pi))

    s_val = np.asarray(target.action_batch(x), dtype=np.complex128)
    log_abs_w = -s_val.real - log_q
    phases = -s_val.imag

    shift = float(np.max(log_abs_w))
    z_hat = complex(np.exp(shift) * np.mean(np.exp(log_abs_w - shift + 1j * phases)))

    return {
        "Z_hat": z_hat,
        "particles": x,
        "log_weights": log_abs_w,
        "phases": phases,
    }
