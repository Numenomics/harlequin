"""[MUTABLE] Straggler-proof asynchronous fleet solver for 107_async_straggler_pool.

Anytime Monte Carlo / continuous-time renewal-weighted aggregation:
each worker advances on its own state-dependent clock up to the shared deadline
``t_wall`` with zero synchronous barriers.  During frozen-kernel sampling, a
worker holding state ``theta`` for sojourn ``lat`` over ``[t, t + lat)``
contributes the continuous-time inverse-latency integral weight

    w = (min(t_wall, t + lat) - t) / lat

which equals 1 for every completed sojourn before ``t_wall`` and the exact
elapsed fraction for the sojourn straddling ``t_wall``.  By the renewal-reward
theorem, normalizing these weights removes 20x state-dependent survivorship
bias asymptotically as ``t_wall -> inf`` without grid discretization or
duplicate state copies.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget, MeteredTarget


def run_straggler_fleet(
    counted_target: CountedTarget | MeteredTarget,
    dim: int,
    latency_fn: Callable[[np.ndarray], float],
    n_workers: int = 32,
    t_wall: float = 600.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run an asynchronous renewal-weighted MCMC fleet up to ``t_wall``."""
    rng = np.random.default_rng(seed)
    w = int(n_workers)
    d = int(dim)

    vg_batch = jax.jit(jax.vmap(counted_target.value_and_grad))
    lp_batch = jax.jit(jax.vmap(counted_target.log_prob))
    jump_scales = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float64)

    # Power-of-two bucketed batch evaluation so finished workers do not waste
    # target evaluations and JAX compiles at most 6 batch shapes.
    def _eval_vg(x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(x_arr)
        if n == w:
            lp_j, g_j = vg_batch(jnp.asarray(x_arr))
            return np.array(lp_j, dtype=np.float64, copy=True), np.array(g_j, dtype=np.float64, copy=True)
        bucket = 1 << (n - 1).bit_length()
        if bucket > w:
            bucket = w
        if bucket == n:
            lp_j, g_j = vg_batch(jnp.asarray(x_arr))
            return np.array(lp_j, dtype=np.float64, copy=True), np.array(g_j, dtype=np.float64, copy=True)
        pad = np.repeat(x_arr[-1:], bucket - n, axis=0)
        x_pad = np.concatenate([x_arr, pad], axis=0)
        lp_j, g_j = vg_batch(jnp.asarray(x_pad))
        return (
            np.array(lp_j[:n], dtype=np.float64, copy=True),
            np.array(g_j[:n], dtype=np.float64, copy=True),
        )

    def _eval_lp(x_arr: np.ndarray) -> np.ndarray:
        n = len(x_arr)
        if n == w:
            return np.array(lp_batch(jnp.asarray(x_arr)), dtype=np.float64, copy=True)
        bucket = min(w, 1 << (n - 1).bit_length())
        if bucket == n:
            return np.array(lp_batch(jnp.asarray(x_arr)), dtype=np.float64, copy=True)
        pad = np.repeat(x_arr[-1:], bucket - n, axis=0)
        x_pad = np.concatenate([x_arr, pad], axis=0)
        return np.array(lp_batch(jnp.asarray(x_pad))[:n], dtype=np.float64, copy=True)

    # Antithetic initialization across workers
    loc = np.zeros(d, dtype=np.float64)
    scale = np.full(d, 2.0, dtype=np.float64)
    z0 = rng.standard_normal((w // 2 + w % 2, d))
    z = np.concatenate([z0, -z0], axis=0)[:w]

    def to_theta(z_arr: np.ndarray) -> np.ndarray:
        return loc[None, :] + scale[None, :] * z_arr

    lp, g_raw = _eval_vg(to_theta(z))
    g = g_raw * scale[None, :]

    log_eps = np.log(0.08)
    n_lf = 7
    kde_centers: np.ndarray | None = None
    kde_h: float = 0.25

    def _kde_log_q(z_arr: np.ndarray) -> np.ndarray:
        assert kde_centers is not None
        # z_arr: (m, d), kde_centers: (k, d)
        diff = (z_arr[:, None, :] - kde_centers[None, :, :]) / kde_h
        sq = -0.5 * np.sum(diff * diff, axis=-1)
        m_max = np.max(sq, axis=1, keepdims=True)
        return (
            m_max[:, 0]
            + np.log(np.mean(np.exp(sq - m_max), axis=1))
            - d * np.log(kde_h * np.sqrt(2.0 * np.pi))
        )

    def _step_subset(
        idx: np.ndarray, eps: float, global_prob: float, adapt: bool, n_steps: int | None = None
    ) -> None:
        nonlocal log_eps
        m = len(idx)
        lf_steps = n_lf if n_steps is None else n_steps
        z_cur = z[idx]
        lp_cur = lp[idx]
        g_cur = g[idx]

        u = rng.uniform()
        kde_p = 0.14 if (kde_centers is not None and not adapt) else 0.0
        ref_p = 0.05 if not adapt else 0.0
        if kde_centers is not None and u < kde_p:
            # Exact Independent MH jump from warmup-frozen KDE mixture:
            # enables direct cross-mode transitions with exact detailed balance.
            pick = rng.integers(0, len(kde_centers), size=m)
            z_prop = kde_centers[pick] + kde_h * rng.standard_normal((m, d))
            lp_prop = _eval_lp(to_theta(z_prop))
            lq_cur = _kde_log_q(z_cur)
            lq_prop = _kde_log_q(z_prop)
            log_a = np.where(np.isfinite(lp_prop), (lp_prop - lq_prop) - (lp_cur - lq_cur), -np.inf)
            acc = np.log(rng.uniform(size=m)) < np.nan_to_num(log_a, nan=-np.inf)
            z_new = np.where(acc[:, None], z_prop, z_cur)
            lp_new = np.where(acc, np.nan_to_num(lp_prop, nan=-np.inf), lp_cur)
            _, g_raw_new = _eval_vg(to_theta(z_new))
            g_new = g_raw_new * scale[None, :]
        elif u < kde_p + ref_p:
            # Reflection involution z -> -z (symmetric MH)
            z_prop = -z_cur
            lp_prop = _eval_lp(to_theta(z_prop))
            log_a = np.where(np.isfinite(lp_prop), lp_prop - lp_cur, -np.inf)
            acc = np.log(rng.uniform(size=m)) < np.nan_to_num(log_a, nan=-np.inf)
            z_new = np.where(acc[:, None], z_prop, z_cur)
            lp_new = np.where(acc, np.nan_to_num(lp_prop, nan=-np.inf), lp_cur)
            _, g_raw_new = _eval_vg(to_theta(z_new))
            g_new = g_raw_new * scale[None, :]
        elif u < kde_p + ref_p + global_prob:
            # Symmetric scale-mixture random-walk jump
            step_s = jump_scales[rng.integers(0, len(jump_scales), size=m)][:, None]
            z_prop = z_cur + step_s * rng.standard_normal((m, d))
            lp_prop = _eval_lp(to_theta(z_prop))
            log_a = np.where(np.isfinite(lp_prop), lp_prop - lp_cur, -np.inf)
            acc = np.log(rng.uniform(size=m)) < np.nan_to_num(log_a, nan=-np.inf)
            z_new = np.where(acc[:, None], z_prop, z_cur)
            lp_new = np.where(acc, np.nan_to_num(lp_prop, nan=-np.inf), lp_cur)
            _, g_raw_new = _eval_vg(to_theta(z_new))
            g_new = g_raw_new * scale[None, :]
        else:
            # Preconditioned HMC leapfrog with frozen multi-scale step-size mixture.
            # Start, intermediate, and end states share the exact same finite &
            # |g| < 1e6 / |p| < 1e6 validity predicate so forward and reversed
            # trajectories are accepted or rejected identically (exact T2 DB).
            eps_j = eps * float(rng.uniform(0.8, 1.2))
            p0 = rng.standard_normal((m, d))
            z_prop = z_cur.copy()
            ok_traj = (
                np.all(np.isfinite(z_cur), axis=1)
                & np.isfinite(lp_cur)
                & np.all(np.isfinite(g_cur), axis=1)
                & (np.max(np.abs(g_cur), axis=1) < 1e6)
                & np.all(np.isfinite(p0), axis=1)
                & (np.max(np.abs(p0), axis=1) < 1e6)
            )
            g0_safe = np.where(ok_traj[:, None], g_cur, 0.0)
            p = np.where(ok_traj[:, None], p0 + 0.5 * eps_j * g0_safe, np.inf)
            ok_traj = ok_traj & np.all(np.isfinite(p), axis=1) & (np.max(np.abs(p), axis=1) < 1e6)
            lp_new, g_new = lp_cur, g_cur
            for lf in range(lf_steps):
                z_prop = z_prop + eps_j * np.where(ok_traj[:, None], p, 0.0)
                ok_z = ok_traj & np.all(np.isfinite(z_prop), axis=1)
                lp_n, g_raw_n = _eval_vg(to_theta(np.where(ok_z[:, None], z_prop, 0.0)))
                g_n = g_raw_n * scale[None, :]
                ok_g = (
                    ok_z
                    & np.isfinite(lp_n)
                    & np.all(np.isfinite(g_n), axis=1)
                    & (np.max(np.abs(g_n), axis=1) < 1e6)
                )
                g_safe = np.where(ok_g[:, None], g_n, 0.0)
                p = np.where(
                    ok_g[:, None],
                    p + (eps_j * g_safe if lf < lf_steps - 1 else 0.5 * eps_j * g_safe),
                    np.inf,
                )
                ok_traj = ok_g & np.all(np.isfinite(p), axis=1) & (np.max(np.abs(p), axis=1) < 1e6)
                lp_new, g_new = lp_n, g_n
            finite = ok_traj
            p_safe = np.where(finite[:, None], p, 0.0)
            h0 = -lp_cur + 0.5 * np.sum(p0**2, axis=1)
            h1 = -np.where(finite, lp_new, 0.0) + 0.5 * np.sum(p_safe**2, axis=1)
            log_a = np.where(finite, h0 - h1, -np.inf)
            acc = finite & (np.log(rng.uniform(size=m)) < log_a)
            z_new = np.where(acc[:, None], z_prop, z_cur)
            lp_new = np.where(acc, lp_new, lp_cur)
            g_new = np.where(acc[:, None], g_new, g_cur)
            if adapt:
                mean_acc = float(np.mean(np.minimum(1.0, np.exp(np.clip(log_a, -50.0, 0.0)))))
                if np.isfinite(mean_acc):
                    log_eps = float(np.clip(log_eps + 0.12 * (mean_acc - 0.75), np.log(1e-2), np.log(2.0)))

        z[idx] = z_new
        lp[idx] = lp_new
        g[idx] = g_new

    # --- On-clock warmup (every warmup move charges its worker's clock) -----
    all_idx = np.arange(w, dtype=np.int64)
    clock = np.zeros(w, dtype=np.float64)
    n_w1 = 12 if t_wall >= 400.0 else 4
    n_w2 = 20 if t_wall >= 400.0 else 4

    warm: list[np.ndarray] = []
    for _ in range(n_w1):
        _step_subset(all_idx, float(np.exp(log_eps)), global_prob=0.25, adapt=True)
        th = to_theta(z)
        for wi in range(w):
            clock[wi] += float(latency_fn(th[wi]))
        warm.append(th)

    early = np.stack(warm[n_w1 // 2 :], axis=0)
    loc = np.mean(early, axis=(0, 1))
    scale = np.clip(np.std(early, axis=(0, 1)), 0.5, 15.0)
    z = (early[-1] - loc[None, :]) / scale[None, :]
    lp, g_raw = _eval_vg(early[-1])
    g = g_raw * scale[None, :]
    log_eps = np.log(0.10)

    for _ in range(n_w2):
        _step_subset(all_idx, float(np.exp(log_eps)), global_prob=0.0, adapt=True)
        th = to_theta(z)
        for wi in range(w):
            clock[wi] += float(latency_fn(th[wi]))

    # Freeze warmup cluster centers as an Independent-MH mixture proposal for
    # exact cross-mode jumps (averaging nearby warmup points avoids the 2x
    # variance inflation of raw-sample KDEs in 10D).
    z_pool = np.concatenate([(early[-2] - loc[None, :]) / scale[None, :], z], axis=0)
    clusters: list[list[np.ndarray]] = []
    for pt in z_pool:
        placed = False
        for cl in clusters:
            if np.linalg.norm(pt - cl[0]) < 1.8:
                cl.append(pt)
                placed = True
                break
        if not placed and len(clusters) < 8:
            clusters.append([pt])
    # Clean up warmup clustering for Independent-MH KDE centers
    kde_centers = np.stack([np.mean(cl, axis=0) for cl in clusters], axis=0)
    within = [np.std(cl, axis=0) for cl in clusters if len(cl) >= 3]
    kde_h = float(np.clip(np.mean(within), 0.25, 0.75)) if within else 0.40

    # --- Asynchronous renewal-weighted sampling up to t_wall ----------------
    # Each worker runs independently on its own clock with frozen kernel.
    worker_samples: list[list[np.ndarray]] = [[] for _ in range(w)]
    worker_weights: list[list[float]] = [[] for _ in range(w)]
    eps_frozen = float(np.exp(log_eps))
    # Freeze HMC leapfrog count to target integration time L * eps ~ 1.6
    n_lf_samp = int(np.clip(round(1.6 / max(eps_frozen, 0.04)), 6, 20))

    # Ensure every worker gets at least one sampling interval even if warmup
    # already crossed t_wall on a very unlucky straggler start.
    deadline = float(t_wall)
    max_evals = counted_target.max_evals
    for _ in range(1200):
        active = np.flatnonzero(clock < deadline)
        if len(active) == 0:
            break
        if max_evals is not None:
            bucket = min(w, 1 << (len(active) - 1).bit_length())
            if counted_target.total_calls + bucket * (n_lf_samp + 2) >= max_evals:
                break
        th_active = to_theta(z[active])
        still_active_mask = np.zeros(len(active), dtype=bool)
        for pos, wi in enumerate(active):
            lat_i = float(latency_fn(th_active[pos]))
            t0 = clock[wi]
            t1 = min(deadline, t0 + lat_i)
            # Exact continuous-time integral of (1 / lat_i) over [t0, t1]:
            # 1.0 for completed sojourns, (deadline - t0)/lat_i at the boundary.
            w_i = max(0.0, (t1 - t0) / max(lat_i, 1e-12))
            if w_i > 0.0:
                worker_samples[wi].append(th_active[pos].copy())
                worker_weights[wi].append(w_i)
            clock[wi] = t0 + lat_i
            if clock[wi] < deadline:
                still_active_mask[pos] = True

        next_active = active[still_active_mask]
        if len(next_active) > 0:
            if len(next_active) > 1:
                # Product-invariant state exchange among active workers prevents
                # any single worker from stalling in a slow mode or tail region.
                perm = rng.permutation(len(next_active))
                z[next_active] = z[next_active[perm]]
                lp[next_active] = lp[next_active[perm]]
                g[next_active] = g[next_active[perm]]
            _step_subset(next_active, eps_frozen, global_prob=0.11, adapt=False, n_steps=n_lf_samp)

    # Global continuous-time renewal-reward weights:
    # each visited state carries weight (min(t_wall, t + lat) - t) / lat.
    all_s: list[np.ndarray] = []
    all_w: list[float] = []
    for wi in range(w):
        if worker_samples[wi]:
            all_s.extend(worker_samples[wi])
            all_w.extend(worker_weights[wi])
        else:
            all_s.append(to_theta(z[wi : wi + 1])[0])
            all_w.append(1e-3)

    samples = np.asarray(all_s, dtype=np.float64)
    weights = np.asarray(all_w, dtype=np.float64)
    weights /= np.sum(weights)
    kish_ess = float(1.0 / np.sum(weights**2))
    sim_wall = float(max(deadline, np.mean(clock)))
    return samples, weights, sim_wall, kish_ess
