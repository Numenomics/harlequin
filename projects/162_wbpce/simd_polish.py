"""Stage 4: order-free log-space Suwa-Todo allocator and the three polish kernels.

All kernels are multiple-proposal transitions: the current state sits in a uniformly
chosen slot ``a`` of a proposal set whose joint law is symmetric in the slot labels,
and the next slot is drawn with :func:`suwa_todo_index_step`, which leaves the slot
weights ``W_j`` invariant. Each kernel therefore leaves the target invariant.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

Array = jnp.ndarray


def suwa_todo_index_step(log_weights: Array, anchor_idx: Array, key: jax.Array) -> Array:
    """Exact O(P) order-free Suwa-Todo transition a -> b with sum_a W_a T_{a->b} = W_b.

    Zero self-rejection whenever max(W) <= 0.5 * sum(W).
    """
    lw = log_weights - jnp.max(log_weights)  # W_max == 1
    w = jnp.exp(lw)
    cum_w = jnp.concatenate([jnp.zeros(1, dtype=w.dtype), jnp.cumsum(w)])
    s_tot = cum_w[-1]
    u_unif = jax.random.uniform(key, dtype=w.dtype)
    z = jnp.mod(cum_w[anchor_idx] + u_unif * w[anchor_idx] + 1.0, s_tot)
    next_idx = jnp.searchsorted(cum_w[1:], z, side="right")
    return jnp.clip(next_idx, 0, w.shape[0] - 1)


@dataclass
class PolishConfig:
    n_chains: int = 32
    n_cycles: int = 60  # upper bound; the run's total budget can stop it earlier
    min_cycles: int = 8
    max_total_evals: int = 100_000  # same cap as Cascade v0.5's default CascadeRunConfig
    pool_size: int = 16  # kernel 4A
    stencil_size: int = 32  # kernel 4B
    frame_dim: int = 8
    leapfrog_steps: int = 8
    chromatic_ratio: float = 0.35
    hmc_min_dim: int = 16
    bf16_min_dim: int = 256
    # At or below this reduced dimension, and when the gate's k-hat shows the Born-TT
    # proposal is a usable global proposal, the cycle runs kernel 4A only: the 4B
    # random-walk stencil cost 2x the evals per cycle and made Eight Schools slightly
    # worse than its IS start. With a broken proposal (k-hat > 1, e.g. the scout never
    # reached the mode) 4A alone freezes every chain, so 4B stays on. Spec: 0 (always 4B).
    pool_only_max_dim: int = 12
    pool_only_max_khat: float = 1.0


def make_polish(log_prob_u, q, J_lin, color_groups, d, cfg: PolishConfig, khat: float = np.inf):
    """Build a jitted macro-cycle ``(U, key) -> (U, stats)`` on ``K`` chains."""
    lp = jax.vmap(log_prob_u)
    lq = jax.vmap(q.log_q)
    K = cfg.n_chains
    P_a = cfg.pool_size
    P_b = cfg.stencil_size
    k_frame = int(min(d, cfg.frame_dim))
    J = jnp.asarray(J_lin)
    Jinv = jnp.linalg.inv(J)
    Jinv_chol = jnp.linalg.cholesky(0.5 * (Jinv + Jinv.T))
    J_chol = jnp.linalg.cholesky(J)
    n_colors = len(color_groups)
    use_chromatic = n_colors > 0 and n_colors / d < cfg.chromatic_ratio
    use_hmc = (not use_chromatic) and d > cfg.hmc_min_dim
    low_precision = d >= cfg.bf16_min_dim
    pool_only = d <= cfg.pool_only_max_dim and bool(khat <= cfg.pool_only_max_khat)
    if pool_only:
        use_chromatic = use_hmc = False

    def safe(x):
        return jnp.where(jnp.isfinite(x), x, -jnp.inf)

    # ---- kernel 4A: independent Born-TT pool
    def kernel_a(U, LP, key):
        k1, k2, k3 = jax.random.split(key, 3)
        Y = q.sample(k1, K * P_a).reshape(K, P_a, d)
        a = jax.random.randint(k2, (K,), 0, P_a)
        Y = Y.at[jnp.arange(K), a].set(U)
        flat = Y.reshape(K * P_a, d)
        lpy = safe(lp(flat)).reshape(K, P_a)
        lqy = lq(flat).reshape(K, P_a)
        lpy = lpy.at[jnp.arange(K), a].set(LP)
        logW = lpy - lqy
        b = jax.vmap(suwa_todo_index_step)(logW, a, jax.random.split(k3, K))
        moved = b != a
        return Y[jnp.arange(K), b], lpy[jnp.arange(K), b], moved

    # ---- kernel 4B: red-black multiscale stencil
    radii = jnp.logspace(-5.0, 1.0, 8)

    def frame_from(Ufrozen, Gfrozen):
        mu = jnp.mean(Ufrozen, 0)
        Xc = Ufrozen - mu
        _, s, Vt = jnp.linalg.svd(Xc, full_matrices=False)
        n_pca = min(k_frame - 1, Vt.shape[0]) if k_frame > 1 else 1
        cols = [Vt[:n_pca].T]
        if k_frame > 1:
            gm = jnp.mean(Gfrozen, 0)
            cols.append((gm / (jnp.linalg.norm(gm) + 1e-300))[:, None])
        F = jnp.concatenate(cols, axis=1)
        Qf, _ = jnp.linalg.qr(F)
        Qf = Qf[:, :k_frame]
        # scale each frame direction by the frozen half's spread along it
        spread = jnp.sqrt(jnp.mean((Xc @ Qf) ** 2, 0) + 1e-12)
        return Qf * spread[None, :]

    def stencil(key):
        dirs = jax.random.normal(key, (P_b, k_frame))
        dirs = dirs / jnp.linalg.norm(dirs, axis=1, keepdims=True)
        r = jnp.repeat(radii, P_b // 8)
        return dirs * r[:, None]

    grad_lp = jax.vmap(jax.grad(log_prob_u))

    def stencil_update(Umove, LPmove, Uframe, key):
        k1, k2, k3 = jax.random.split(key, 3)
        Gf = grad_lp(Uframe)
        Fm = frame_from(Uframe, jnp.where(jnp.isfinite(Gf), Gf, 0.0))
        Z = stencil(k1)
        n = Umove.shape[0]
        a = jax.random.randint(k2, (n,), 0, P_b)
        off = (Z[None, :, :] - Z[a][:, None, :]) @ Fm.T  # (n, P_b, d)
        Y = Umove[:, None, :] + off
        lpy = safe(lp(Y.reshape(n * P_b, d))).reshape(n, P_b)
        lpy = lpy.at[jnp.arange(n), a].set(LPmove)
        b = jax.vmap(suwa_todo_index_step)(lpy, a, jax.random.split(k3, n))
        return Y[jnp.arange(n), b], lpy[jnp.arange(n), b], b != a

    def kernel_b(U, LP, key):
        h = K // 2
        k1, k2 = jax.random.split(key)
        Ur, LPr, mr = stencil_update(U[:h], LP[:h], U[h:], k1)
        U = U.at[:h].set(Ur)
        LP = LP.at[:h].set(LPr)
        Ub, LPb, mb = stencil_update(U[h:], LP[h:], U[:h], k2)
        U = U.at[h:].set(Ub)
        LP = LP.at[h:].set(LPb)
        return U, LP, jnp.concatenate([mr, mb])

    # ---- kernel 4C: chromatic sweep or ballistic burst
    vg = jax.vmap(jax.value_and_grad(log_prob_u))

    def grad_fn(X):
        if low_precision:
            _, g = vg(X.astype(jnp.bfloat16).astype(X.dtype))
            return g.astype(jnp.bfloat16).astype(X.dtype)
        return vg(X)[1]

    def kernel_hmc(U, LP, key):
        k1, k2, k3 = jax.random.split(key, 3)
        eps = jax.random.uniform(k1, (), minval=0.25, maxval=0.55) / jnp.sqrt(d**0.25)
        p0 = jax.random.normal(k2, U.shape) @ J_chol.T  # p ~ N(0, J)
        x, p = U, p0
        g = grad_fn(x)
        p = p + 0.5 * eps * g
        for i in range(cfg.leapfrog_steps):
            x = x + eps * p @ Jinv.T
            g = grad_fn(x)
            p = p + (eps if i < cfg.leapfrog_steps - 1 else 0.5 * eps) * g
        lpx = safe(lp(x))

        def kin(pp):
            return 0.5 * jnp.sum((pp @ Jinv.T) * pp, 1)

        log_acc = (lpx - kin(p)) - (LP - kin(p0))
        acc = jnp.log(jax.random.uniform(k3, (K,))) < log_acc
        return jnp.where(acc[:, None], x, U), jnp.where(acc, lpx, LP), acc

    sd_diag = jnp.sqrt(jnp.diag(Jinv))

    def kernel_chromatic(U, LP, key):
        moved = jnp.zeros(K, dtype=bool)
        for c, grp in enumerate(color_groups):
            kc = jax.random.fold_in(key, c)
            k1, k2 = jax.random.split(kc)
            step = 2.38 / jnp.sqrt(grp.size) * sd_diag[grp]
            prop = U.at[:, grp].add(jax.random.normal(k1, (K, grp.size)) * step)
            lpp = safe(lp(prop))
            acc = jnp.log(jax.random.uniform(k2, (K,))) < lpp - LP
            U = jnp.where(acc[:, None], prop, U)
            LP = jnp.where(acc, lpp, LP)
            moved = moved | acc
        return U, LP, moved

    @jax.jit
    def cycle(U, LP, key):
        ka, kb, kc, kp = jax.random.split(key, 4)
        U, LP, ma = kernel_a(U, LP, ka)
        if pool_only:
            z = jnp.zeros(K, dtype=bool)
            return U, LP, jnp.stack([jnp.mean(ma), jnp.mean(z), jnp.mean(z)])
        perm = jax.random.permutation(kp, K)  # fresh red/black split each cycle
        U, LP = U[perm], LP[perm]
        U, LP, mb = kernel_b(U, LP, kb)
        mc = jnp.zeros(K, dtype=bool)
        if use_chromatic:
            U, LP, mc = kernel_chromatic(U, LP, kc)
        elif use_hmc:
            U, LP, mc = kernel_hmc(U, LP, kc)
        return U, LP, jnp.stack([jnp.mean(ma), jnp.mean(mb), jnp.mean(mc)])

    evals_per_cycle = K * (P_a - 1) + (0 if pool_only else K * P_b + K) + (
        K * n_colors if use_chromatic else (K * (cfg.leapfrog_steps + 1) if use_hmc else 0)
    )
    mode = "pool_only" if pool_only else "chromatic" if use_chromatic else ("hmc_bf16" if (use_hmc and low_precision) else ("hmc" if use_hmc else "none"))
    return cycle, evals_per_cycle, mode


def run_polish(log_prob_u, q, sd, color_groups, U0, key, meter, cfg: PolishConfig | None = None, khat: float = np.inf):
    cfg = cfg or PolishConfig()
    d = U0.shape[1]
    cycle, epc, mode = make_polish(log_prob_u, q, sd.J_lin, color_groups, d, cfg, khat)
    U = jnp.asarray(U0)
    LP = jax.vmap(log_prob_u)(U)
    meter.add(U.shape[0], "polish")
    left = cfg.max_total_evals - meter.n
    n_cycles = int(np.clip(left // (epc * meter.unit), cfg.min_cycles, cfg.n_cycles))
    trace, moves = [], []
    for t in range(n_cycles):
        U, LP, mv = cycle(U, LP, jax.random.fold_in(key, t))
        meter.add(epc, "polish")
        trace.append(np.asarray(U))
        moves.append(np.asarray(mv))
    chains = np.stack(trace, axis=1)  # (K, T, d)
    return chains, {"move_rates": np.mean(moves, 0).tolist(), "kernel_4c": mode, "evals_per_cycle": epc, "n_cycles": n_cycles}
