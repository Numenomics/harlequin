"""Graph-structured non-reversible replica exchange (Project 22).

Connects all ``K`` tempered replicas ``pi_beta(x) propto p_0(x)^(1-beta) p(x)^beta``
from a unimodal Gaussian reference ``p_0`` at ``beta = 0`` to the target ``p``
at ``beta = 1`` via:

1. A connected non-reversible swap graph combining Deterministic Even/Odd (DEO)
   adjacent ladder edges ``(k, k+1)`` for every ``k = 0 .. K-2`` with interior
   2-hop chord edges ``(k, k+2)`` on a periodic non-reversible schedule.  All
   endpoints stay strictly connected through the interior tempering ladder (no
   direct hot-cold bypass edge).
2. Syed et al. (2022) communication-barrier ladder adaptation during burn-in,
   equalising the local rejection barrier ``int sigma_H(beta) dbeta`` across
   all ``K - 1`` intervals, then freezing ``betas`` before production sampling.
3. Exact Gibbs refresh at ``beta = 0`` from ``p_0`` and MALA local updates on
   all tempered replicas ``beta > 0``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _fit_unimodal_reference(
    counted_target, dim: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a unimodal diagonal Gaussian reference N(mu, diag(var)) from short probes.

    Using a unimodal Gaussian reference keeps tempering genuine on multimodal
    targets while matching the target's rough location and scale so the
    communication barrier stays well-scaled across dimensions.
    """
    rng = np.random.default_rng(seed + 10007)
    starts = rng.normal(0.0, 3.5, size=(16, dim))
    vag = counted_target.value_and_grad
    pts = np.empty_like(starts)
    for i in range(len(starts)):
        x = np.array(starts[i], dtype=np.float64)
        for _ in range(12):
            _, g = vag(jnp.asarray(x))
            g = np.clip(np.asarray(g), -15.0, 15.0)
            x = x + 0.25 * g
        pts[i] = x
    mu = np.mean(pts, axis=0)
    # Inflate variance slightly so p_0 cleanly covers all discovered basins.
    var = np.var(pts, axis=0) + 1.5
    var = np.clip(var, 1.0, 36.0)
    return mu, var


def _adapt_betas(betas: np.ndarray, h_samples: np.ndarray) -> np.ndarray:
    """Equalise the Syed et al. (2022) barrier int sigma_H(beta) dbeta across rungs."""
    k = len(betas)
    sig = np.std(h_samples, axis=0)
    floor = max(float(np.max(sig)) * 0.02, 1e-3)
    sig = np.maximum(sig, floor)
    grid = np.linspace(0.0, 1.0, 257)
    sig_grid = np.interp(grid, betas, sig)
    cum = np.concatenate(
        [[0.0], np.cumsum(0.5 * (sig_grid[1:] + sig_grid[:-1]) * np.diff(grid))]
    )
    if cum[-1] <= 0.0:
        return np.linspace(0.0, 1.0, k)
    targets = np.linspace(0.0, cum[-1], k)
    new = np.interp(targets, cum, grid)
    new[0], new[-1] = 0.0, 1.0
    return np.maximum.accumulate(new)


def _attempt_edges(
    edges: list[tuple[int, int]],
    betas: np.ndarray,
    states: np.ndarray,
    lp_targets: np.ndarray,
    g_targets: np.ndarray,
    lp_refs: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Attempt Metropolis swaps on a disjoint set of graph edges."""
    for i, j in edges:
        db = betas[j] - betas[i]
        log_alpha = db * ((lp_targets[i] - lp_refs[i]) - (lp_targets[j] - lp_refs[j]))
        if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
            states[[i, j]] = states[[j, i]]
            lp_targets[[i, j]] = lp_targets[[j, i]]
            g_targets[[i, j]] = g_targets[[j, i]]
            lp_refs[[i, j]] = lp_refs[[j, i]]
            labels[[i, j]] = labels[[j, i]]


def run_parallel_tempering(
    counted_target,
    dim: int,
    seed: int = 0,
    n_replicas: int = 12,
    n_rounds: int = 2000,
    burn_in: int = 250,
    n_local: int = 2,
) -> tuple[np.ndarray, float]:
    """Run connected graph-structured non-reversible parallel tempering.

    Returns cold samples ``(1, n_rounds - burn_in, dim)`` and the true
    post-burn-in round-trip rate across the full temperature ladder.
    """
    mu0, var0 = _fit_unimodal_reference(counted_target, dim, seed)
    mu0_j = jnp.asarray(mu0)
    inv_var0_j = jnp.asarray(1.0 / var0)
    std0_np = np.sqrt(var0)
    norm_const0 = -0.5 * float(np.sum(np.log(2.0 * np.pi * var0)))

    def _lp0(x):
        diff = x - mu0_j
        return norm_const0 - 0.5 * jnp.sum(inv_var0_j * diff * diff)

    def _grad0(x):
        return -(x - mu0_j) * inv_var0_j

    @jax.jit
    def _round_local(hot_x, states, lpts, gts, betas_arr, eps_arr, z_noise, u_acc):
        """Evaluate fresh hot state and run MALA on replicas 1..K-1 in one JIT call."""
        lpt0, gt0 = counted_target.value_and_grad(hot_x)
        lp00 = _lp0(hot_x)

        def _one_replica(carry, inputs):
            x, lpt, gt, beta, eps, z_seq, u_seq = inputs
            lp0 = _lp0(x)
            g0 = _grad0(x)
            lp = (1.0 - beta) * lp0 + beta * lpt
            g = (1.0 - beta) * g0 + beta * gt
            half_eps2 = 0.5 * eps * eps
            inv_2eps2 = 1.0 / (2.0 * eps * eps)

            def _step(st, zu):
                xc, lpc, gc, lptc, gtc, lp0c = st
                z, u = zu
                mean_fwd = xc + half_eps2 * gc
                xp = mean_fwd + eps * z
                lptp, gtp = counted_target.value_and_grad(xp)
                lp0p = _lp0(xp)
                g0p = _grad0(xp)
                lpp = (1.0 - beta) * lp0p + beta * lptp
                gp = (1.0 - beta) * g0p + beta * gtp
                mean_rev = xp + half_eps2 * gp
                lqf = -inv_2eps2 * jnp.sum((xp - mean_fwd) ** 2)
                lqr = -inv_2eps2 * jnp.sum((xc - mean_rev) ** 2)
                acc = jnp.log(u) < ((lpp + lqr) - (lpc + lqf))
                return (
                    jnp.where(acc, xp, xc),
                    jnp.where(acc, lpp, lpc),
                    jnp.where(acc, gp, gc),
                    jnp.where(acc, lptp, lptc),
                    jnp.where(acc, gtp, gtc),
                    jnp.where(acc, lp0p, lp0c),
                ), None

            (xf, _, _, lptf, gtf, lp0f), _ = jax.lax.scan(
                _step, (x, lp, g, lpt, gt, lp0), (z_seq, u_seq)
            )
            return carry, (xf, lptf, gtf, lp0f)

        _, (new_states, new_lpts, new_gts, new_lp0s) = jax.lax.scan(
            _one_replica, None, (states, lpts, gts, betas_arr, eps_arr, z_noise, u_acc)
        )
        return lpt0, gt0, lp00, new_states, new_lpts, new_gts, new_lp0s

    @jax.jit
    def _eval_init(x):
        lpt, gt = counted_target.value_and_grad(x)
        return lpt, gt, _lp0(x)

    rng = np.random.default_rng(seed + 7919)

    def _refresh_hot() -> np.ndarray:
        return mu0 + std0_np * rng.normal(size=dim)

    states = np.stack([_refresh_hot() for _ in range(n_replicas)])
    lp_targets = np.empty(n_replicas, dtype=np.float64)
    g_targets = np.empty((n_replicas, dim), dtype=np.float64)
    lp_refs = np.empty(n_replicas, dtype=np.float64)
    for k in range(n_replicas):
        lpt_k, gt_k, lp0_k = _eval_init(jnp.asarray(states[k]))
        lp_targets[k] = float(lpt_k)
        g_targets[k] = np.asarray(gt_k, dtype=np.float64)
        lp_refs[k] = float(lp0_k)

    labels = np.arange(n_replicas)
    dirs = np.zeros(n_replicas, dtype=np.int64)
    dirs[0] = 1
    dirs[-1] = -1
    round_trips = 0

    betas_np = np.linspace(0.0, 1.0, n_replicas) ** 1.5
    kept = n_rounds - burn_in
    cold_samples = np.zeros((1, kept, dim), dtype=np.float64)
    h_history = np.zeros((burn_in, n_replicas), dtype=np.float64)

    # Connected non-reversible swap graph:
    # Even/odd DEO adjacent matchings across ALL edges (0,1)..(K-2,K-1) plus
    # periodic 2-hop chord matchings (never connecting 0 directly to K-1).
    even_edges = [(k, k + 1) for k in range(0, n_replicas - 1, 2)]
    odd_edges = [(k, k + 1) for k in range(1, n_replicas - 1, 2)]
    chord_a = [(k, k + 2) for k in range(0, n_replicas - 2, 3) if not (k == 0 and k + 2 == n_replicas - 1)]
    chord_b = [(k, k + 2) for k in range(1, n_replicas - 2, 3) if not (k == 0 and k + 2 == n_replicas - 1)]
    adapt_steps = {burn_in // 2, burn_in - 1}

    for r in range(n_rounds):
        # Exact Gibbs refresh at beta = 0 + MALA on tempered replicas 1..K-1.
        states[0] = _refresh_hot()
        eps = 0.55 / np.sqrt(0.15 + np.asarray(betas_np[1:]))
        z_noise = rng.normal(size=(n_replicas - 1, n_local, dim))
        u_acc = rng.uniform(size=(n_replicas - 1, n_local))
        lpt0, gt0, lp00, s_j, lpt_j, gt_j, lp0_j = _round_local(
            jnp.asarray(states[0]),
            jnp.asarray(states[1:]),
            jnp.asarray(lp_targets[1:]),
            jnp.asarray(g_targets[1:]),
            jnp.asarray(betas_np[1:]),
            jnp.asarray(eps),
            jnp.asarray(z_noise),
            jnp.asarray(u_acc),
        )
        lp_targets[0] = float(lpt0)
        g_targets[0] = np.asarray(gt0, dtype=np.float64)
        lp_refs[0] = float(lp00)
        states[1:] = np.asarray(s_j, dtype=np.float64)
        lp_targets[1:] = np.asarray(lpt_j, dtype=np.float64)
        g_targets[1:] = np.asarray(gt_j, dtype=np.float64)
        lp_refs[1:] = np.asarray(lp0_j, dtype=np.float64)

        if r < burn_in:
            h_history[r] = lp_targets - lp_refs
            if r in adapt_steps:
                start_h = 0 if r == burn_in // 2 else burn_in // 2
                betas_np = _adapt_betas(betas_np, h_history[start_h : r + 1])

        # Non-reversible DEO swap sweep across ALL adjacent edges (0..K-1),
        # plus periodic 2-hop chord matching for faster graph transport.
        if r % 2 == 0:
            _attempt_edges(even_edges, betas_np, states, lp_targets, g_targets, lp_refs, labels, rng)
            if r % 4 == 0 and chord_b:
                _attempt_edges(chord_b, betas_np, states, lp_targets, g_targets, lp_refs, labels, rng)
        else:
            _attempt_edges(odd_edges, betas_np, states, lp_targets, g_targets, lp_refs, labels, rng)
            if r % 4 == 1 and chord_a:
                _attempt_edges(chord_a, betas_np, states, lp_targets, g_targets, lp_refs, labels, rng)

        if r == burn_in - 1:
            dirs[:] = 0
            dirs[labels[0]] = 1
            dirs[labels[-1]] = -1
            round_trips = 0

        if r >= burn_in:
            lbl_hot = labels[0]
            if dirs[lbl_hot] == -1:
                round_trips += 1
            dirs[lbl_hot] = 1
            lbl_cold = labels[-1]
            dirs[lbl_cold] = -1
            cold_samples[0, r - burn_in] = states[-1]

    return cold_samples, float(round_trips / max(kept, 1))
