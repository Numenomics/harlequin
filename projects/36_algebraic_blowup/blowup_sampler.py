"""[MUTABLE] Baseline Euclidean HMC sampler for singular/degenerate posteriors.

Replace or augment this with online degeneracy detection and local
birational/coordinate blow-up transforms with exact Jacobian corrections
and exact Metropolis-Hastings detailed balance.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def sample_singular_posterior(
    target: CountedTarget,
    dim: int,
    n_chains: int,
    n_samples: int,
    seed: int,
    init_scale: float = 1.0,
) -> np.ndarray:
    """Sample a singular/degenerate posterior using standard Euclidean HMC.

    Returns array of shape ``(n_chains, n_samples, dim)``.
    """
    rng = np.random.default_rng(seed)
    n_warmup = 200
    n_leapfrog = 8
    total_steps = n_warmup + n_samples

    chains = np.empty((n_chains, n_samples, dim), dtype=np.float64)

    for c in range(n_chains):
        q = rng.normal(0.0, init_scale, size=dim)
        lp_q_arr, grad_q_arr = target.value_and_grad(jnp.asarray(q, dtype=jnp.float64))
        lp_q = float(lp_q_arr)
        grad_q = np.asarray(grad_q_arr, dtype=np.float64)

        step_size = 0.08
        target_accept = 0.70

        for step in range(total_steps):
            p = rng.standard_normal(dim)
            kin_q = 0.5 * float(np.dot(p, p))

            q_prop = q.copy()
            p_prop = p.copy()
            grad_prop = grad_q.copy()

            # Leapfrog integrator
            p_prop = p_prop + 0.5 * step_size * grad_prop
            diverged = False
            for lf in range(n_leapfrog):
                q_prop = q_prop + step_size * p_prop
                if not np.all(np.isfinite(q_prop)) or np.max(np.abs(q_prop)) > 1e4:
                    diverged = True
                    break
                lp_prop_arr, grad_prop_arr = target.value_and_grad(
                    jnp.asarray(q_prop, dtype=jnp.float64)
                )
                lp_prop = float(lp_prop_arr)
                grad_prop = np.asarray(grad_prop_arr, dtype=np.float64)
                if lf < n_leapfrog - 1:
                    p_prop = p_prop + step_size * grad_prop
            if not diverged:
                p_prop = p_prop + 0.5 * step_size * grad_prop

            if diverged or not (np.isfinite(lp_prop) and np.all(np.isfinite(grad_prop))):
                accept_prob = 0.0
            else:
                kin_prop = 0.5 * float(np.dot(p_prop, p_prop))
                log_alpha = (lp_prop - kin_prop) - (lp_q - kin_q)
                accept_prob = min(1.0, float(np.exp(min(0.0, log_alpha)))) if np.isfinite(log_alpha) else 0.0

            if rng.uniform() < accept_prob:
                q = q_prop
                lp_q = lp_prop
                grad_q = grad_prop

            # Simple Robbins-Monro step-size adaptation during warmup
            if step < n_warmup:
                adapt_rate = 1.0 / (step + 10.0)
                step_size *= float(np.exp(adapt_rate * (accept_prob - target_accept)))
                step_size = float(np.clip(step_size, 1e-4, 0.5))
            else:
                chains[c, step - n_warmup] = q

    return chains
