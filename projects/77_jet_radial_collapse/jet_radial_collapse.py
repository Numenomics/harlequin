"""[MUTABLE] Taylor-Mode AD Radial-Ray Collapse (baseline: Laplace/diagonal-Gaussian IS)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def fit_and_sample(
    counted_target: CountedTarget,
    dim: int,
    n_samples: int = 1024,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a tractable proposal and return ``(samples, exact_log_q)``.

    Baseline: Short Adam MAP search + diagonal-Gaussian Laplace scale in
    Cartesian coordinates.
    """
    rng = np.random.default_rng(seed)
    theta = jnp.zeros(dim, dtype=jnp.float64)

    # Short gradient ascent to locate high-density region
    lr = 0.05
    m = jnp.zeros(dim, dtype=jnp.float64)
    v = jnp.zeros(dim, dtype=jnp.float64)
    for step in range(1, 61):
        _, grad = counted_target.value_and_grad(theta)
        # Ascent on log_prob
        g = jnp.clip(grad, -100.0, 100.0)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g**2)
        m_hat = m / (1.0 - 0.9**step)
        v_hat = v / (1.0 - 0.999**step)
        theta = theta + lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)

    mu = np.asarray(theta, dtype=np.float64)

    # Estimate diagonal curvature via finite difference of gradient along random/coord probes
    eps = 1e-3
    _, g_plus = counted_target.value_and_grad(jnp.asarray(mu + eps))
    _, g_minus = counted_target.value_and_grad(jnp.asarray(mu - eps))
    neg_diag_hess = np.maximum(-(np.asarray(g_plus) - np.asarray(g_minus)) / (2.0 * eps), 1e-2)
    scales = np.clip(1.0 / np.sqrt(neg_diag_hess), 0.1, 3.0)

    z = rng.normal(0.0, 1.0, size=(n_samples, dim))
    samples = mu[None, :] + z * scales[None, :]
    log_q = -0.5 * np.sum(z**2, axis=-1) - np.sum(np.log(scales)) - 0.5 * dim * np.log(2.0 * np.pi)
    return samples, log_q
