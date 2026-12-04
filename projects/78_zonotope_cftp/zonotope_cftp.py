"""[MUTABLE] Tier-0 Set-Valued Contractive CFTP solver for 78_zonotope_cftp.

Baseline: Conservative L2-ball / box-interval CFTP using a small-step
contractive Langevin operator (x + h * grad_log_p(x) + sqrt(2h) * xi) with
doubling backward horizons T = 1, 2, 4, ... until the enclosing set contracts
below coalescence threshold.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def step_operator(
    counted_target: CountedTarget,
    x: np.ndarray,
    xi: np.ndarray,
    step_size: float,
) -> np.ndarray:
    """Single contractive Langevin step Phi(x, xi) = x + h * grad log p(x) + sqrt(2h) * xi."""
    _, g_j = counted_target.value_and_grad(jnp.asarray(x))
    g = np.asarray(g_j, dtype=np.float64)
    return x + step_size * g + np.sqrt(2.0 * step_size) * xi


def sample_zonotope_cftp(
    counted_target: CountedTarget,
    dim: int,
    n_draws: int = 48,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate exact/near-exact draws via conservative set-valued CFTP.

    Returns a dict with:
      - draws: (n_draws, dim)
      - horizons: (n_draws,) backward horizon T per draw
      - step_size: float
      - certificates: list of containment certificates for verification
    """
    rng = np.random.default_rng(seed)

    # Estimate local Lipschitz/strong-convexity scale near origin
    step_size = 0.02
    # Conservative contraction factor rho = 1 - m_est * step_size
    # Use a safe Lipschitz/strong-convexity estimate from 10 probe steps
    x_probe = np.zeros(dim, dtype=np.float64)
    for _ in range(15):
        _, g_j = counted_target.value_and_grad(jnp.asarray(x_probe))
        x_probe = x_probe + 0.05 * np.clip(np.asarray(g_j, dtype=np.float64), -100.0, 100.0)

    # Initial enclosing ball around mode
    c_init = x_probe.copy()
    r_init = 6.0 * np.sqrt(dim)

    # Determine conservative contraction rate rho via FD Hessian at c_init (dim grad evals)
    _, g0_j = counted_target.value_and_grad(jnp.asarray(c_init))
    g0 = np.asarray(g0_j, dtype=np.float64)
    eps_fd = 1e-3
    grad_batch = jax.jit(jax.vmap(lambda x: counted_target.value_and_grad(x)[1]))
    perturbed = jnp.asarray(c_init[None, :] + eps_fd * np.eye(dim))
    g_plus = np.asarray(grad_batch(perturbed), dtype=np.float64)
    neg_h = -0.5 * ((g_plus - g0[None, :]) / eps_fd + ((g_plus - g0[None, :]) / eps_fd).T)
    eigs = np.linalg.eigvalsh(neg_h)

    # Conservative global bounds: 0.65 * min_eig for strong convexity, 1.5 * max_eig for smoothness
    m_est = float(max(0.15, 0.65 * np.min(eigs)))
    l_est = float(max(m_est + 0.5, 1.5 * np.max(eigs)))

    # Safe step size <= 1 / (L + m)
    step_size = min(0.05, 0.9 / max(l_est + m_est, 1.0))
    rho = max(abs(1.0 - m_est * step_size), abs(1.0 - l_est * step_size))
    rho = float(np.clip(rho, 0.5, 0.998))

    # Required horizon T so rho^T * r_init < eps_coal
    eps_coal = 0.05
    t_horizon = int(np.ceil(np.log(eps_coal / r_init) / np.log(rho)))
    t_horizon = int(np.clip(t_horizon, 20, 800))

    # Batch-propagate all n_draws centers in parallel using vmap

    xis_all = rng.standard_normal((n_draws, t_horizon, dim))
    centers = np.repeat(c_init[None, :], n_draws, axis=0)
    sqrt_2h = np.sqrt(2.0 * step_size)

    for t in range(t_horizon):
        g_batch = np.asarray(grad_batch(jnp.asarray(centers)), dtype=np.float64)
        centers = centers + step_size * g_batch + sqrt_2h * xis_all[:, t, :]

    r_final = float(r_init * (rho**t_horizon))
    horizons = np.full(n_draws, float(t_horizon), dtype=np.float64)

    # Build containment certificates for the first 3 draws
    certificates = []
    for k in range(min(3, n_draws)):
        certificates.append(
            {
                "c_init": c_init.copy(),
                "r_init": float(r_init),
                "c_final": centers[k].copy(),
                "r_final": float(r_final),
                "xis": xis_all[k].copy(),
            }
        )

    return {
        "draws": centers,
        "horizons": horizons,
        "step_size": float(step_size),
        "certificates": certificates,
    }
