"""[MUTABLE] Straggler-proof asynchronous fleet solver for 107_async_straggler_pool.

Baseline: Synchronous barrier across W=32 parallel workers (MALA/RWMH).
Every worker completes the same number of steps per round; round latency is
the maximum worker latency in that round (slow simulated wall-clock, zero
survivorship bias).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget
from shared.metrics import is_ess


def run_straggler_fleet(
    counted_target: CountedTarget,
    dim: int,
    latency_fn: Callable[[np.ndarray], float],
    n_workers: int = 32,
    t_wall: float = 600.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run W parallel workers under state-dependent latency.

    Args:
        counted_target: Metered target exposing log_prob and value_and_grad.
        dim: Dimensionality of theta.
        latency_fn: Function mapping theta (dim,) -> positive simulated step latency.
        n_workers: Number of parallel workers (default 32).
        t_wall: Target simulated wall-clock budget.
        seed: Random seed.

    Returns:
        (samples, weights, simulated_wall_time, ess_estimate)
        where samples has shape (N, dim) and weights has shape (N,) summing to 1.
    """
    rng = np.random.default_rng(seed)

    # Batch value_and_grad via vmap for fast CPU execution
    vg_batch = jax.jit(jax.vmap(counted_target.value_and_grad))

    # Initialize W workers with wider dispersion to cover tails
    q = rng.normal(0.0, 2.0, size=(n_workers, dim))
    lp_j, g_j = vg_batch(jnp.asarray(q))
    lp = np.asarray(lp_j, dtype=np.float64)
    g = np.asarray(g_j, dtype=np.float64)

    step_size = 0.25 / np.sqrt(max(dim, 1))
    n_leapfrog = 5
    sim_wall = 0.0
    n_warmup = 25
    kept_samples: list[np.ndarray] = []

    # Synchronous barrier: run HMC rounds until simulated wall time reaches t_wall
    # (and at least 35 post-warmup rounds). Stopping at a completed round boundary
    # guarantees zero survivorship bias across workers.
    round_idx = 0
    while sim_wall < t_wall or round_idx < n_warmup + 35:
        round_idx += 1
        p0 = rng.standard_normal((n_workers, dim))
        q_cur = q.copy()
        p_cur = p0.copy()
        g_cur = np.clip(g, -200.0, 200.0)

        # Leapfrog integration across all W workers in parallel
        p_cur = p_cur + 0.5 * step_size * g_cur
        for lf in range(n_leapfrog):
            q_cur = q_cur + step_size * p_cur
            lp_new_j, g_new_j = vg_batch(jnp.asarray(q_cur))
            lp_new = np.asarray(lp_new_j, dtype=np.float64)
            g_new = np.clip(np.asarray(g_new_j, dtype=np.float64), -200.0, 200.0)
            if lf < n_leapfrog - 1:
                p_cur = p_cur + step_size * g_new
            else:
                p_cur = p_cur + 0.5 * step_size * g_new

        h_cur = -lp + 0.5 * np.sum(p0**2, axis=1)
        h_prop = -lp_new + 0.5 * np.sum(p_cur**2, axis=1)
        log_alpha = h_cur - h_prop
        finite_prop = np.isfinite(lp_new) & np.all(np.isfinite(g_new), axis=1)
        accept = finite_prop & (np.log(rng.uniform(size=n_workers)) < log_alpha)

        q = np.where(accept[:, None], q_cur, q)
        lp = np.where(accept, lp_new, lp)
        g = np.where(accept[:, None], g_new, g)

        # Synchronous barrier latency = max over all 32 workers (per HMC round)
        round_latencies = [float(latency_fn(q[w])) for w in range(n_workers)]
        sim_wall += max(round_latencies)

        if round_idx <= n_warmup:
            acc_rate = float(np.mean(accept))
            step_size *= float(np.exp(0.15 * (acc_rate - 0.65)))
            step_size = float(np.clip(step_size, 1e-3, 1.5))
        else:
            kept_samples.append(q.copy())

    samples_arr = np.concatenate(kept_samples, axis=0)  # (N_rounds * W, dim)
    n_total = len(samples_arr)
    weights = np.full(n_total, 1.0 / n_total, dtype=np.float64)

    # Estimate effective sample size using chain-averaged split-ESS or simple batch ESS
    # Shape: (W, N_rounds, dim)
    chains = np.stack(kept_samples, axis=1)  # (W, N_rounds, dim)
    from shared.metrics import min_ess

    ess = float(min_ess(chains))
    return samples_arr, weights, float(sim_wall), ess
