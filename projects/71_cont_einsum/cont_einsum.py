"""Baseline solver for Project 71: Continuous Einsum Marginalization (T2, Functional).

Baseline: Joint HMC over global + continuous nuisance variables on a
hierarchical linear-Gaussian model with exact analytical marginalized posterior.
"""

from __future__ import annotations

import numpy as np


def infer_global_marginal(
    model,
    seed: int = 0,
    n_chains: int = 4,
    n_warmup: int = 60,
    n_samples: int = 300,
    n_leapfrog: int = 4,
    eps: float = 0.08,
) -> dict[str, np.ndarray]:
    """Run joint HMC over (theta, z) and return global parameter chains (C, N, D_g)."""
    rng = np.random.default_rng(seed)
    dim = model.dim
    d_g = model.d_global
    chains = np.zeros((n_chains, n_samples, d_g), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, 0.3, size=(dim,))
        lp, _ = model.value_and_grad(q)
        cur_eps = eps
        for t in range(n_warmup + n_samples):
            p = rng.normal(size=(dim,))
            k_cur = 0.5 * float(np.sum(p * p))
            q_new = q.copy()
            p_new = p.copy()
            _, g = model.value_and_grad(q_new)
            p_new = p_new + 0.5 * cur_eps * g
            for step in range(n_leapfrog):
                q_new = q_new + cur_eps * p_new
                lp_new, g = model.value_and_grad(q_new)
                if step < n_leapfrog - 1:
                    p_new = p_new + cur_eps * g
            p_new = p_new + 0.5 * cur_eps * g
            k_new = 0.5 * float(np.sum(p_new * p_new))
            log_alpha = (lp_new - k_new) - (lp - k_cur)
            if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                q, lp = q_new, float(lp_new)
                acc = 1.0
            else:
                acc = 0.0

            if t < n_warmup:
                cur_eps = float(np.clip(cur_eps * np.exp(0.04 * (acc - 0.65)), 1e-3, 0.4))
            else:
                chains[c, t - n_warmup] = q[:d_g]

    return {"global_chains": chains}
