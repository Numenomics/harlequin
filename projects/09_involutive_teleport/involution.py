"""Mutable solver for 09_involutive_teleport: Involutive MCMC & Mode Teleportation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget


def involution_map(z: np.ndarray) -> np.ndarray:
    """Exact involution T(x, v) = (-x, -v) on augmented state z = (x, v)."""
    return -np.asarray(z, dtype=np.float64)


def run_sampler(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 350,
    burn_in: int = 100,
    hmc_step_size: float = 0.12,
    n_leapfrog: int = 5,
    rw_prob: float = 0.3,
    rw_scale: float = 3.0,
) -> np.ndarray:
    """Standard HMC + isotropic random-walk mixture baseline."""
    rng = np.random.default_rng(seed)
    vag_vmap = jax.jit(jax.vmap(metered_target.value_and_grad))
    lp_vmap = jax.jit(jax.vmap(metered_target.log_prob))

    x = rng.normal(0.0, 2.0, size=(n_chains, dim))
    lp_j, g_j = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
    lp = np.array(lp_j, dtype=np.float64, copy=True)
    g = np.array(g_j, dtype=np.float64, copy=True)

    draws = np.empty((n_chains, n_steps - burn_in, dim), dtype=np.float64)
    for t in range(n_steps):
        if rng.uniform() < rw_prob:
            # Isotropic random-walk jump
            x_prop = x + rw_scale * rng.normal(size=(n_chains, dim))
            lp_prop = np.array(lp_vmap(jnp.asarray(x_prop, dtype=jnp.float64)), dtype=np.float64, copy=True)
            log_alpha = lp_prop - lp
            acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
            if np.any(acc):
                x[acc] = x_prop[acc]
                lp_new, g_new = vag_vmap(jnp.asarray(x, dtype=jnp.float64))
                lp = np.array(lp_new, dtype=np.float64, copy=True)
                g = np.array(g_new, dtype=np.float64, copy=True)
        else:
            # Standard HMC step
            p = rng.normal(size=(n_chains, dim))
            k0 = 0.5 * np.sum(p**2, axis=-1)
            x_prop = x.copy()
            p_prop = p + 0.5 * hmc_step_size * np.clip(g, -1e3, 1e3)
            g_prop = g.copy()
            for l_step in range(n_leapfrog):
                x_prop = x_prop + hmc_step_size * p_prop
                lp_j, g_j = vag_vmap(jnp.asarray(x_prop, dtype=jnp.float64))
                lp_prop = np.asarray(lp_j, dtype=np.float64)
                g_prop = np.asarray(g_j, dtype=np.float64)
                if l_step < n_leapfrog - 1:
                    p_prop = p_prop + hmc_step_size * np.clip(g_prop, -1e3, 1e3)
            p_prop = p_prop + 0.5 * hmc_step_size * np.clip(g_prop, -1e3, 1e3)
            k1 = 0.5 * np.sum(p_prop**2, axis=-1)
            log_alpha = (lp_prop - k1) - (lp - k0)
            acc = np.isfinite(log_alpha) & (np.log(rng.uniform(size=n_chains)) < log_alpha)
            x[acc] = x_prop[acc]
            lp[acc] = lp_prop[acc]
            g[acc] = g_prop[acc]

        if t >= burn_in:
            draws[:, t - burn_in, :] = x

    return draws
