"""Baseline Replica Exchange Graph: 1D Non-Reversible Parallel Tempering (DEO).

Runs K=8 replicas from a tractable Gaussian reference prior (beta=0) to the
target posterior (beta=1) using Deterministic Even-Odd (DEO) swap moves
(Syed et al., 2022) and JIT-compiled per-replica MALA exploration.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def run_parallel_tempering(
    counted_target,
    dim: int,
    seed: int = 0,
    n_replicas: int = 8,
    n_rounds: int = 800,
    burn_in: int = 150,
    n_local: int = 3,
    ref_std: float = 3.2,
) -> tuple[np.ndarray, float]:
    """Run 1D non-reversible DEO Parallel Tempering on CPU.

    Returns:
        cold_samples: Array of shape ``(1, n_rounds - burn_in, dim)`` at ``beta = 1``.
        round_trip_rate: Fraction of rounds completing a full hot-cold-hot trip.
    """
    rng = np.random.default_rng(seed)
    betas = jnp.asarray(np.linspace(0.0, 1.0, n_replicas, dtype=np.float64) ** 2)
    step_sizes = jnp.asarray(0.45 / np.sqrt(0.15 + np.asarray(betas)))
    inv_var0 = 1.0 / (ref_std ** 2)

    def _tempered_vg(x, beta):
        lp_t, g_t = counted_target.value_and_grad(x)
        lp_0 = -0.5 * inv_var0 * jnp.sum(x ** 2)
        g_0 = -inv_var0 * x
        lp = (1.0 - beta) * lp_0 + beta * lp_t
        g = (1.0 - beta) * g_0 + beta * g_t
        return lp, g, lp_t, lp_0

    @jax.jit
    def _local_mala_all(states, betas_arr, eps_arr, z_noise, u_acc):
        def _one_replica(carry, inputs):
            x, beta, eps, z_seq, u_seq = inputs
            lp, g, lpt, lp0 = _tempered_vg(x, beta)
            half_eps2 = 0.5 * eps * eps
            inv_2eps2 = 1.0 / (2.0 * eps * eps)

            def _step(st, zu):
                xc, lpc, gc, lptc, lp0c = st
                z, u = zu
                mean_fwd = xc + half_eps2 * gc
                xp = mean_fwd + eps * z
                lpp, gp, lptp, lp0p = _tempered_vg(xp, beta)
                mean_rev = xp + half_eps2 * gp
                lqf = -inv_2eps2 * jnp.sum((xp - mean_fwd) ** 2)
                lqr = -inv_2eps2 * jnp.sum((xc - mean_rev) ** 2)
                acc = jnp.log(u) < ((lpp + lqr) - (lpc + lqf))
                return (
                    jnp.where(acc, xp, xc),
                    jnp.where(acc, lpp, lpc),
                    jnp.where(acc, gp, gc),
                    jnp.where(acc, lptp, lptc),
                    jnp.where(acc, lp0p, lp0c),
                ), None

            (xf, _, _, lptf, lp0f), _ = jax.lax.scan(_step, (x, lp, g, lpt, lp0), (z_seq, u_seq))
            return carry, (xf, lptf, lp0f)

        _, (new_states, lpts, lp0s) = jax.lax.scan(
            _one_replica, None, (states, betas_arr, eps_arr, z_noise, u_acc)
        )
        return new_states, lpts, lp0s

    states = rng.normal(0.0, ref_std, size=(n_replicas, dim))
    labels = np.arange(n_replicas)
    dirs = np.zeros((n_replicas,), dtype=np.int64)
    dirs[0] = 1
    dirs[-1] = -1
    round_trips = 0

    kept = n_rounds - burn_in
    cold_samples = np.zeros((1, kept, dim), dtype=np.float64)
    betas_np = np.asarray(betas)

    for r in range(n_rounds):
        # Exact refresh at beta=0
        states[0] = rng.normal(0.0, ref_std, size=(dim,))
        z_noise = rng.normal(size=(n_replicas, n_local, dim))
        u_acc = rng.uniform(size=(n_replicas, n_local))
        s_j, lpt_j, lp0_j = _local_mala_all(jnp.asarray(states), betas, step_sizes, jnp.asarray(z_noise), jnp.asarray(u_acc))
        states = np.array(s_j, dtype=np.float64, copy=True)
        lp_targets = np.array(lpt_j, dtype=np.float64, copy=True)
        lp_refs = np.array(lp0_j, dtype=np.float64, copy=True)

        # Non-reversible DEO swap sweep
        start = r % 2
        for k in range(start, n_replicas - 1, 2):
            db = betas_np[k + 1] - betas_np[k]
            log_alpha = db * ((lp_targets[k] - lp_refs[k]) - (lp_targets[k + 1] - lp_refs[k + 1]))
            if np.log(rng.uniform()) < log_alpha:
                states[[k, k + 1]] = states[[k + 1, k]]
                lp_targets[[k, k + 1]] = lp_targets[[k + 1, k]]
                lp_refs[[k, k + 1]] = lp_refs[[k + 1, k]]
                labels[[k, k + 1]] = labels[[k + 1, k]]

        lbl_hot = labels[0]
        if dirs[lbl_hot] == -1:
            round_trips += 1
        dirs[lbl_hot] = 1
        lbl_cold = labels[-1]
        dirs[lbl_cold] = -1

        if r >= burn_in:
            cold_samples[0, r - burn_in] = states[-1]

    round_trip_rate = float(round_trips / max(n_rounds, 1))
    return cold_samples, round_trip_rate
