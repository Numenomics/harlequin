"""Baseline solver for Project 68: Ricci Flatten (T2, MCMC Stream).

Baseline: Diagonal-preconditioned Euclidean HMC on funnels and curved ridges
(neals_funnel_10d, rosenbrock_10d, neals_funnel_20d).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def _leapfrog(
    counted_target,
    q: np.ndarray,
    p: np.ndarray,
    eps: float,
    n_steps: int,
    inv_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    q_new = q.copy()
    p_new = p.copy()
    lp, grad = counted_target.value_and_grad(jnp.asarray(q_new))
    grad = np.asarray(grad, dtype=np.float64)
    p_new = p_new + 0.5 * eps * grad
    for step in range(n_steps):
        q_new = q_new + eps * inv_mass * p_new
        lp, grad = counted_target.value_and_grad(jnp.asarray(q_new))
        grad = np.asarray(grad, dtype=np.float64)
        if step < n_steps - 1:
            p_new = p_new + eps * grad
    p_new = p_new + 0.5 * eps * grad
    return q_new, -p_new, float(lp)


def sample_ricci_flatten(
    counted_target,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_warmup: int = 80,
    n_samples: int = 250,
    n_leapfrog: int = 5,
) -> np.ndarray:
    """Run diagonal-preconditioned Euclidean HMC and return chains (C, N, D)."""
    rng = np.random.default_rng(seed)
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 0.8, size=(dim,))
        lp = float(counted_target.log_prob(jnp.asarray(q)))
        eps = 0.12
        inv_mass = np.ones(dim, dtype=np.float64)
        mass_sqrt = np.ones(dim, dtype=np.float64)
        warmup_qs = []

        for t in range(n_warmup + n_samples):
            p = rng.normal(0.0, 1.0, size=(dim,)) * mass_sqrt
            k_cur = 0.5 * float(np.sum((p * p) * inv_mass))
            q_prop, p_prop, lp_prop = _leapfrog(counted_target, q, p, eps, n_leapfrog, inv_mass)
            k_prop = 0.5 * float(np.sum((p_prop * p_prop) * inv_mass))
            log_alpha = (lp_prop - k_prop) - (lp - k_cur)
            if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                q, lp = q_prop, lp_prop
                acc = 1.0
            else:
                acc = 0.0

            if t < n_warmup:
                eps = float(np.clip(eps * np.exp(0.04 * (acc - 0.65)), 1e-3, 0.5))
                warmup_qs.append(q.copy())
                if t == n_warmup - 1 and len(warmup_qs) >= 20:
                    w_arr = np.asarray(warmup_qs[-40:], dtype=np.float64)
                    var = np.clip(np.var(w_arr, axis=0), 1e-2, 25.0)
                    inv_mass = var
                    mass_sqrt = 1.0 / np.sqrt(inv_mass)
            else:
                chains[c, t - n_warmup] = q

    return chains
