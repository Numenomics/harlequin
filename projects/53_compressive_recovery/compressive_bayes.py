"""Literature baseline for Project 53: Compressive Recovery.

Low-order orthogonal polynomial least-squares log-density fit (zero gradients,
<= 512 design evaluations leaving >= 1,024 evals for exact IS) yielding a
normalized Gaussian proposal.
"""

from __future__ import annotations

import numpy as np


def fit_compressive_bayes(target, seed: int = 0) -> dict:
    """Fit a low-order polynomial least-squares Gaussian surrogate without gradients."""
    dim = int(target.dim)
    rng = np.random.default_rng(seed)

    # Use 512 evaluations so 1,024 remain for exact IS under the 2,000-eval cap
    n_fit = 512
    x_pts = rng.uniform(-2.5, 2.5, size=(n_fit, dim))
    y_lp = np.asarray(target.log_prob_batch(x_pts), dtype=np.float64)

    # Basis: [1, x_1..x_d, -0.5 * x_1^2..-0.5 * x_d^2]
    Phi = np.column_stack([np.ones(n_fit), x_pts, -0.5 * (x_pts**2)])
    coeffs, _, _, _ = np.linalg.lstsq(Phi, y_lp, rcond=None)

    b = coeffs[1 : 1 + dim]
    prec_diag = np.maximum(coeffs[1 + dim : 1 + 2 * dim], 0.25)
    mu = b / prec_diag
    scales = 1.0 / np.sqrt(prec_diag)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - float(np.sum(np.log(scales)))

    def sample(n: int, s: int = 0) -> np.ndarray:
        r = np.random.default_rng(s)
        return mu[None, :] + r.normal(0.0, 1.0, size=(n, dim)) * scales[None, :]

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        z = (arr - mu[None, :]) / scales[None, :]
        return log_norm - 0.5 * np.sum(z**2, axis=-1)

    return {"sample": sample, "log_q": log_q}
