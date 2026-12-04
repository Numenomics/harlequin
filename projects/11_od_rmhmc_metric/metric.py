"""Mutable solver for 11_od_rmhmc_metric: O(d) Riemannian & Preconditioned HMC."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget


def run_preconditioned_hmc(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_warmup: int = 100,
    n_samples: int = 250,
    n_leapfrog: int = 5,
    base_step_size: float = 0.08,
) -> np.ndarray:
    """Diagonal preconditioned Euclidean HMC baseline."""
    rng = np.random.default_rng(seed)
    vag_vmap = jax.jit(jax.vmap(metered_target.value_and_grad))

    x = rng.normal(0.0, 0.5, size=(n_chains, dim))
    lp_j, g_j = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
    lp = np.array(lp_j, dtype=np.float64, copy=True)
    g = np.array(g_j, dtype=np.float64, copy=True)

    inv_mass = np.ones(dim, dtype=np.float64)
    sqrt_mass = 1.0 / np.sqrt(inv_mass)
    step_size = base_step_size
    warmup_draws = []
    draws = np.empty((n_chains, n_samples, dim), dtype=np.float64)

    total_steps = n_warmup + n_samples
    for t in range(total_steps):
        p = rng.normal(size=(n_chains, dim)) * sqrt_mass[None, :]
        k0 = 0.5 * np.sum((p**2) * inv_mass[None, :], axis=-1)

        x_prop = x.copy()
        p_prop = p + 0.5 * step_size * np.clip(g, -1e3, 1e3)
        g_prop = g.copy()
        for l_step in range(n_leapfrog):
            x_prop = x_prop + step_size * (p_prop * inv_mass[None, :])
            lp_j, g_j = vag_vmap(jnp.asarray(x_prop, dtype=jnp.float64))
            lp_prop = np.asarray(lp_j, dtype=np.float64)
            g_prop = np.asarray(g_j, dtype=np.float64)
            if l_step < n_leapfrog - 1:
                p_prop = p_prop + step_size * np.clip(g_prop, -1e3, 1e3)
        p_prop = p_prop + 0.5 * step_size * np.clip(g_prop, -1e3, 1e3)
        k1 = 0.5 * np.sum((p_prop**2) * inv_mass[None, :], axis=-1)

        log_alpha = (lp_prop - k1) - (lp - k0)
        acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
        x[acc] = x_prop[acc]
        lp[acc] = lp_prop[acc]
        g[acc] = g_prop[acc]

        if t < n_warmup:
            warmup_draws.append(x.copy())
            acc_rate = float(np.mean(acc))
            if acc_rate < 0.5:
                step_size *= 0.95
            elif acc_rate > 0.85:
                step_size = min(step_size * 1.05, 0.5)
            if t == n_warmup - 1 and len(warmup_draws) > 20:
                w_arr = np.concatenate(warmup_draws[20:], axis=0)
                est_var = np.var(w_arr, axis=0)
                inv_mass = np.clip(est_var, 1e-2, 100.0)
                sqrt_mass = 1.0 / np.sqrt(inv_mass)
        else:
            draws[:, t - n_warmup, :] = x

    return draws
