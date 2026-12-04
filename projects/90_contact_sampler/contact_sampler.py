"""[MUTABLE] Baseline velocity-Verlet HMC for 90_contact_sampler.

Standard leapfrog HMC with full Gaussian momentum refreshment and warmup
step-size + diagonal mass-matrix adaptation.
"""

from __future__ import annotations

import numpy as np


def _leapfrog(
    target,
    q: np.ndarray,
    p: np.ndarray,
    grad_q: np.ndarray,
    lp_q: float,
    step_size: np.ndarray,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]:
    q_cur = q.copy()
    p_cur = p.copy() + 0.5 * step_size * grad_q
    for step in range(n_steps):
        q_cur = q_cur + step_size * p_cur
        lp_new, grad_new = target.value_and_grad(q_cur)
        if not np.isfinite(lp_new) or not np.all(np.isfinite(grad_new)):
            return q, p, lp_q, grad_q, False
        if step < n_steps - 1:
            p_cur = p_cur + step_size * grad_new
    p_cur = p_cur + 0.5 * step_size * grad_new
    return q_cur, -p_cur, float(lp_new), grad_new, True


def run_chains(
    target,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """Run standard velocity-Verlet HMC with full momentum refreshment."""
    rng = np.random.default_rng(seed)
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)
    n_leapfrog = 6

    for c in range(n_chains):
        q = rng.normal(0.0, 0.25, size=dim)
        lp, grad = target.value_and_grad(q)
        eps = 0.15 / np.sqrt(max(dim, 1))
        inv_mass_sqrt = np.ones(dim, dtype=np.float64)
        warmup_draws = []

        total_iters = n_warmup + n_samples
        for it in range(total_iters):
            p = rng.normal(0.0, 1.0, size=dim)
            step_vec = eps * inv_mass_sqrt
            q_prop, p_prop, lp_prop, grad_prop, ok = _leapfrog(
                target, q, p, grad, lp, step_vec, n_leapfrog
            )
            if ok:
                h_cur = -lp + 0.5 * float(np.sum(p * p))
                h_prop = -lp_prop + 0.5 * float(np.sum(p_prop * p_prop))
                log_alpha = h_cur - h_prop
                if np.log(rng.uniform()) < log_alpha:
                    q, lp, grad = q_prop, lp_prop, grad_prop
                    acc = 1.0
                else:
                    acc = 0.0
            else:
                acc = 0.0

            if it < n_warmup:
                eps *= np.exp(0.05 * (acc - 0.65))
                eps = float(np.clip(eps, 1e-4, 1.5))
                warmup_draws.append(q.copy())
                if it == int(0.75 * n_warmup) and len(warmup_draws) >= 20:
                    std = np.std(np.asarray(warmup_draws[len(warmup_draws) // 2 :]), axis=0)
                    inv_mass_sqrt = np.clip(std, 0.05, 10.0)
            else:
                chains[c, it - n_warmup] = q

    return chains
