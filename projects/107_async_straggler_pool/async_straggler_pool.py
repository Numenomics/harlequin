"""[MUTABLE] Straggler-proof asynchronous fleet solver for 107_async_straggler_pool.

Anytime Monte Carlo aggregation (Murray et al.): each worker runs its own
state-dependent simulated clock up to the shared deadline.  States are read at
*deterministic clock-inspection times* rather than after a fixed number of
moves, so a partially completed move is never conditioned on.  A state observed
at a random clock time is seen with probability proportional to its sojourn
time; weighting each observation by the inverse of the latency drawn for that
sojourn removes the inspection-paradox / survivorship bias exactly.  No worker
blocks on any other and there is no synchronous barrier.
"""

from __future__ import annotations

import os
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget
from shared.metrics import min_ess


def run_straggler_fleet(
    counted_target: CountedTarget,
    dim: int,
    latency_fn: Callable[[np.ndarray], float],
    n_workers: int = 32,
    t_wall: float = 600.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Aggregate locally-clocked HMC workers by inverse-latency inspection weights."""
    rng = np.random.default_rng(seed)
    w = int(n_workers)
    d = int(dim)

    vg_batch = jax.jit(jax.vmap(counted_target.value_and_grad))
    lp_batch = jax.jit(jax.vmap(counted_target.log_prob))

    # Broad antithetic initialization gives every region a fighting chance
    # without any target-specific knowledge.
    loc = np.zeros(d, dtype=np.float64)
    scale = np.full(d, 2.0, dtype=np.float64)
    z0 = rng.standard_normal((w // 2 + w % 2, d))
    z = np.concatenate([z0, -z0], axis=0)[:w]

    def to_theta(z: np.ndarray) -> np.ndarray:
        return loc + scale * z

    theta = to_theta(z)
    lp_j, g_j = vg_batch(jnp.asarray(theta))
    lp = np.asarray(lp_j, dtype=np.float64)
    g = np.asarray(g_j, dtype=np.float64) * scale[None, :]

    log_eps = np.log(0.2)
    n_lf = 6
    jump_scales = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float64)

    def hmc_round(
        z_cur: np.ndarray, lp_cur: np.ndarray, g_cur: np.ndarray, eps: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        p0 = rng.standard_normal((w, d))
        z_prop = z_cur.copy()
        p = p0 + 0.5 * eps * g_cur
        lp_new, g_new = lp_cur, g_cur
        for lf in range(n_lf):
            z_prop = z_prop + eps * p
            lp_n_j, g_n_j = vg_batch(jnp.asarray(to_theta(z_prop)))
            lp_new = np.asarray(lp_n_j, dtype=np.float64)
            g_new = np.asarray(g_n_j, dtype=np.float64) * scale[None, :]
            p = p + (eps * g_new if lf < n_lf - 1 else 0.5 * eps * g_new)
        h0 = -lp_cur + 0.5 * np.sum(p0**2, axis=1)
        h1 = -lp_new + 0.5 * np.sum(p**2, axis=1)
        log_alpha = np.where(np.isfinite(h1), h0 - h1, -np.inf)
        log_alpha = np.where(np.isfinite(log_alpha), log_alpha, -np.inf)
        finite = (
            np.isfinite(lp_new)
            & np.all(np.isfinite(g_new), axis=1)
            & np.all(np.isfinite(z_prop), axis=1)
        )
        accept = finite & (np.log(rng.uniform(size=w)) < log_alpha)
        return (
            np.where(accept[:, None], z_prop, z_cur),
            np.where(accept, lp_new, lp_cur),
            np.where(accept[:, None], g_new, g_cur),
            float(np.mean(np.exp(log_alpha))),
        )

    def global_round(
        z_cur: np.ndarray, lp_cur: np.ndarray, g_cur: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Symmetric scale-mixture jump; mixes isolated modes and heavy tails."""
        step = jump_scales[rng.integers(0, len(jump_scales), size=w)][:, None]
        z_prop = z_cur + step * rng.standard_normal((w, d))
        lp_prop = np.asarray(lp_batch(jnp.asarray(to_theta(z_prop))), dtype=np.float64)
        log_alpha = np.where(np.isfinite(lp_prop), lp_prop - lp_cur, -np.inf)
        accept = np.log(rng.uniform(size=w)) < np.nan_to_num(log_alpha, nan=-np.inf)
        z_new = np.where(accept[:, None], z_prop, z_cur)
        lp_new = np.where(accept, np.nan_to_num(lp_prop, nan=-np.inf), lp_cur)
        g_new = np.asarray(
            vg_batch(jnp.asarray(to_theta(z_new)))[1], dtype=np.float64
        ) * scale[None, :]
        return z_new, lp_new, g_new

    def reflect_round(
        z_cur: np.ndarray, lp_cur: np.ndarray, g_cur: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Involution-based mode hop: theta -> 2*loc - theta (symmetric MH)."""
        z_prop = -z_cur
        lp_prop = np.asarray(lp_batch(jnp.asarray(to_theta(z_prop))), dtype=np.float64)
        log_alpha = np.where(np.isfinite(lp_prop), lp_prop - lp_cur, -np.inf)
        accept = np.log(rng.uniform(size=w)) < np.nan_to_num(log_alpha, nan=-np.inf)
        z_new = np.where(accept[:, None], z_prop, z_cur)
        lp_new = np.where(accept, np.nan_to_num(lp_prop, nan=-np.inf), lp_cur)
        g_new = np.asarray(
            vg_batch(jnp.asarray(to_theta(z_new)))[1], dtype=np.float64
        ) * scale[None, :]
        return z_new, lp_new, g_new

    def move(
        eps: float, global_prob: float, adapt: bool, swap_prob: float = 0.0
    ) -> np.ndarray:
        nonlocal z, lp, g, log_eps
        # Exchanging whole states between workers leaves the product target
        # pi^W invariant and decorrelates individual worker trajectories.
        if swap_prob > 0.0 and rng.uniform() < swap_prob:
            perm = rng.permutation(w)
            z, lp, g = z[perm], lp[perm], g[perm]
        u = rng.uniform()
        if u < 0.05:
            z, lp, g = reflect_round(z, lp, g)
        elif u < 0.05 + global_prob:
            z, lp, g = global_round(z, lp, g)
        else:
            z, lp, g, acc = hmc_round(z, lp, g, eps)
            if adapt and np.isfinite(acc):
                log_eps += 0.06 * (acc - 0.75)
                log_eps = float(np.clip(log_eps, np.log(1e-2), np.log(2.0)))
        return to_theta(z)

    # --- warmup: adapt geometry and step size (off-clock) -------------------
    warm: list[np.ndarray] = []
    for _ in range(12):
        warm.append(move(float(np.exp(log_eps)), global_prob=0.25, adapt=True))
    early = np.stack(warm[6:], axis=0)
    loc = np.mean(early, axis=(0, 1))
    scale = np.clip(np.std(early, axis=(0, 1)), 0.6, 15.0)
    z = (early[-1] - loc) / scale
    lp = np.asarray(vg_batch(jnp.asarray(early[-1]))[0], dtype=np.float64)
    g = np.asarray(vg_batch(jnp.asarray(early[-1]))[1], dtype=np.float64) * scale[None, :]
    log_eps = np.log(0.3)
    for _ in range(10):
        move(float(np.exp(log_eps)), global_prob=0.25, adapt=True)

    # --- asynchronous inspection over a deterministic clock grid -----------
    n_grid = 600
    dt = float(t_wall) / n_grid
    recorded = np.empty((w, n_grid, d), dtype=np.float64)
    inv_lat = np.empty((w, n_grid), dtype=np.float64)
    filled = np.zeros(w, dtype=np.int64)
    clock = np.zeros(w, dtype=np.float64)

    theta = to_theta(z)
    lat = np.asarray([latency_fn(ti) for ti in theta], dtype=np.float64)

    for _ in range(4000):
        # Record every deterministic inspection time inside the current sojourn.
        for wi in range(w):
            if filled[wi] >= n_grid:
                continue
            k0 = max(int(np.ceil(clock[wi] / dt - 0.5)), 0)
            k1 = min(int(np.ceil((clock[wi] + lat[wi]) / dt - 0.5)), n_grid)
            n_new = k1 - k0
            if n_new > 0:
                recorded[wi, filled[wi] : filled[wi] + n_new] = theta[wi]
                inv_lat[wi, filled[wi] : filled[wi] + n_new] = 1.0 / lat[wi]
                filled[wi] += n_new
        if np.all(filled >= n_grid):
            break

        clock += lat
        theta = move(float(np.exp(log_eps)), global_prob=0.2, adapt=False, swap_prob=1.0)
        lat = np.asarray([latency_fn(ti) for ti in theta], dtype=np.float64)

    samples = recorded.reshape(w * n_grid, d)
    weights = inv_lat.reshape(w * n_grid)
    weights /= np.sum(weights)
    ess = float(min_ess(recorded))

    if os.environ.get("DEBUG107"):
        print(
            f"  DBG eps={np.exp(log_eps):.3f} scale={np.round(scale, 2)} "
            f"filled_min={filled.min()} w_eff={1.0 / np.sum(weights**2):.1f} ess={ess:.1f}"
        )
    return samples, weights, float(t_wall), ess
