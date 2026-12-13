"""[MUTABLE] Zero-sample Curl-Gauge Liouville Flow Matching.

Parameterizes a 4-step time-dependent velocity field

    v_phi(x, t_k) = v_lin(x, t_k) + v_coup(x, t_k)

where:
- v_lin(x, t_k) = (a_k * x + b_k) + alpha_k * J x combines a diagonal
  divergence-carrying dilation with an exact divergence-free 2x2 block
  skew-symmetric curl gauge (div(J x) = tr(J) = 0).
- v_coup(x, t_k) acts on alternating coordinate partitions (x_A, x_B) with
  v_B(x) = s_k(x_A) * x_B + tau_k(x_A), where s_k carries the exact
  divergence sum_i s_{k,i}(x_A) and tau_k(x_A) is a divergence-free nonlinear
  shear/curl field.

A monotone radial warp at t = 0 handles heavy-tailed targets while reducing
to the identity on light-tailed targets. Parameters phi are stacked across the
4 ODE steps and trained with zero target samples inside a single compiled
jax.lax.scan loop by minimizing the exact Liouville continuity PDE residual
along the geometric annealing path pi_t(x) propto p_0(x)^(1-t) pi(x)^t
together with terminal reverse-KL alignment, using only MeteredTarget public
methods.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget

N_ODE_STEPS = 4
DT = 1.0 / N_ODE_STEPS


def _phi1(u: jax.Array) -> jax.Array:
    """Smoothly evaluate (exp(u) - 1) / u without cancellation near u = 0."""
    return jnp.where(
        jnp.abs(u) > 1e-4,
        jnp.expm1(u) / jnp.where(jnp.abs(u) > 1e-4, u, 1.0),
        1.0 + 0.5 * u + (u * u) / 6.0 + (u * u * u) / 24.0,
    )


def _block2_lin_step(
    x: jax.Array,
    a: jax.Array,
    b: jax.Array,
    alpha: jax.Array,
    dt: float,
    inverse: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Exact ODE step of dx/dt = a * x + b + alpha * J x over step size dt."""
    dim = x.shape[-1]
    n_pairs = dim // 2
    s_dt = -dt if inverse else dt

    a_even = a[: 2 * n_pairs : 2]
    a_odd = a[1 : 2 * n_pairs : 2]
    m = 0.5 * (a_even + a_odd)
    d = 0.5 * (a_even - a_odd)
    disc = d * d - alpha * alpha
    em = jnp.exp(s_dt * m)

    abs_disc = jnp.abs(disc)
    w = jnp.sqrt(jnp.maximum(abs_disc, 1e-12))
    sw = s_dt * w
    c = jnp.where(disc >= 0.0, jnp.cosh(sw), jnp.cos(sw))
    s_over_w = jnp.where(
        abs_disc > 1e-10,
        jnp.where(disc >= 0.0, jnp.sinh(sw) / w, jnp.sin(sw) / w),
        s_dt * (1.0 + (s_dt * s_dt * disc) / 6.0),
    )

    m00 = em * (c + d * s_over_w)
    m01 = em * (-alpha * s_over_w)
    m10 = em * (alpha * s_over_w)
    m11 = em * (c - d * s_over_w)

    x_in = (x - dt * b) if inverse else x
    x_even = x_in[..., : 2 * n_pairs : 2]
    x_odd = x_in[..., 1 : 2 * n_pairs : 2]

    y_even = m00 * x_even + m01 * x_odd
    y_odd = m10 * x_even + m11 * x_odd

    if dim % 2 == 1:
        y_last = jnp.exp(s_dt * a[-1]) * x_in[..., -1:]
        y_pairs = jnp.stack([y_even, y_odd], axis=-1).reshape(*x.shape[:-1], 2 * n_pairs)
        y = jnp.concatenate([y_pairs, y_last], axis=-1)
    else:
        y = jnp.stack([y_even, y_odd], axis=-1).reshape(*x.shape[:-1], 2 * n_pairs)

    if not inverse:
        y = y + dt * b

    logdet = jnp.full(x.shape[:-1], dt * jnp.sum(a), dtype=x.dtype)
    return y, logdet


def _lin_velocity(
    x: jax.Array, a: jax.Array, b: jax.Array, alpha: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Evaluate v_lin(x) = a * x + b + alpha * J x and its exact divergence."""
    dim = x.shape[-1]
    n_pairs = dim // 2
    x_even = x[..., : 2 * n_pairs : 2]
    x_odd = x[..., 1 : 2 * n_pairs : 2]
    jx_pairs = jnp.stack([-x_odd, x_even], axis=-1).reshape(*x.shape[:-1], 2 * n_pairs)
    if dim % 2 == 1:
        jx = jnp.concatenate([jx_pairs, jnp.zeros_like(x[..., -1:])], axis=-1)
    else:
        jx = jx_pairs
    v = a * x + b + alpha * jx
    div = jnp.full(x.shape[:-1], jnp.sum(a), dtype=x.dtype)
    return v, div


def _make_masks(dim: int) -> jax.Array:
    """Four complementary coordinate masks of shape (4, dim)."""
    idx = np.arange(dim)
    m0 = (idx % 2 == 0).astype(np.float64)
    m1 = 1.0 - m0
    half = max(1, dim // 2)
    m2 = (idx < half).astype(np.float64)
    m3 = 1.0 - m2
    return jnp.asarray(np.stack([m0, m1, m2, m3], axis=0), dtype=jnp.float64)


def _mlp_apply(w1: jax.Array, b1: jax.Array, w2: jax.Array, b2: jax.Array, x_cond: jax.Array):
    """Single-hidden-layer MLP mapping x_cond -> (scale_rate s, curl_shear tau)."""
    dim = x_cond.shape[-1]
    # Dimension-scaled amplitude cap prevents small-width MLP overfitting in high dimensions.
    damp = 1.0 / (1.0 + 0.002 * float(dim * dim))
    h = jax.nn.silu(x_cond @ w1 + b1)
    out = h @ w2 + b2
    raw_s = out[..., :dim]
    raw_tau = out[..., dim:]
    s = (6.0 * damp) * jnp.tanh(raw_s / 6.0)
    tau = (8.0 * damp) * jnp.tanh(raw_tau / 8.0)
    return s, tau


def _coup_step(
    x: jax.Array,
    mask: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
    dt: float,
    inverse: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Exact ODE step of dx_B/dt = s(x_A) * x_B + tau(x_A), dx_A/dt = 0."""
    x_cond = x * mask
    s_all, tau_all = _mlp_apply(w1, b1, w2, b2, x_cond)
    act = 1.0 - mask
    s = s_all * act
    tau = tau_all * act

    u = dt * s
    exp_u = jnp.exp(u)
    shift = dt * _phi1(u) * tau

    if not inverse:
        y = x_cond + act * (exp_u * x + shift)
    else:
        y = x_cond + act * (jnp.exp(-u) * (x - shift))

    logdet = jnp.sum(u, axis=-1)
    return y, logdet


def _coup_velocity(
    x: jax.Array,
    mask: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate v_coup(x) and its exact divergence sum_{i in B} s_i(x_A)."""
    x_cond = x * mask
    s_all, tau_all = _mlp_apply(w1, b1, w2, b2, x_cond)
    act = 1.0 - mask
    s = s_all * act
    tau = tau_all * act
    v = s * x + tau
    div = jnp.sum(s, axis=-1)
    return v, div


def _radial_forward(z: jax.Array, raw_gamma: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Monotone heavy-tail radial warp y = (1 + r^2 / d)^gamma * z, gamma >= 0."""
    dim = z.shape[-1]
    gamma = 0.45 * jax.nn.sigmoid(raw_gamma)
    r2 = jnp.sum(z * z, axis=-1, keepdims=True)
    base = 1.0 + r2 / dim
    scale = base**gamma
    y = scale * z
    logdet = dim * jnp.log(scale[..., 0]) + jnp.log(
        1.0 + (2.0 * gamma * (r2[..., 0] / dim)) / base[..., 0]
    )
    return y, logdet


def _radial_inverse(y: jax.Array, raw_gamma: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact Newton inverse of the monotone radial warp."""
    dim = y.shape[-1]
    gamma = 0.45 * jax.nn.sigmoid(raw_gamma)
    ry = jnp.sqrt(jnp.maximum(jnp.sum(y * y, axis=-1), 1e-24))

    def newton_step(r, _):
        base = 1.0 + (r * r) / dim
        f = r * (base**gamma) - ry
        df = (base**gamma) * (1.0 + (2.0 * gamma * (r * r) / dim) / base)
        r_new = jnp.maximum(r - f / jnp.maximum(df, 1e-12), 1e-12)
        return r_new, None

    r0 = jnp.minimum(ry, jnp.power(jnp.maximum(ry, 1e-12), 1.0 / (1.0 + 2.0 * gamma)))
    r, _ = jax.lax.scan(newton_step, r0, None, length=8)
    base = 1.0 + (r * r) / dim
    scale = base**gamma
    z = y / scale[..., None]
    logdet = dim * jnp.log(scale) + jnp.log(1.0 + (2.0 * gamma * (r * r) / dim) / base)
    return z, logdet


def _init_params(dim: int, seed: int, init_mu: np.ndarray, init_log_sd: np.ndarray) -> dict:
    """Initialize stacked 4-step curl-gauge Liouville flow parameters."""
    rng = np.random.default_rng(seed)
    hidden = 36 if dim <= 32 else 20
    a_init = np.clip(init_log_sd, -5.0, 5.0)
    b_all = np.zeros((N_ODE_STEPS, dim), dtype=np.float64)
    b_all[-1] = init_mu * N_ODE_STEPS
    alpha_all = np.array([0.02 * ((-1.0) ** k) for k in range(N_ODE_STEPS)], dtype=np.float64)

    return {
        "raw_gamma": jnp.asarray(-5.0, dtype=jnp.float64),
        "a": jnp.asarray(np.tile(a_init[None, :], (N_ODE_STEPS, 1)), dtype=jnp.float64),
        "b": jnp.asarray(b_all, dtype=jnp.float64),
        "alpha": jnp.asarray(alpha_all, dtype=jnp.float64),
        "w1": jnp.asarray(
            rng.normal(0.0, 0.08 / np.sqrt(dim), size=(N_ODE_STEPS, dim, hidden)),
            dtype=jnp.float64,
        ),
        "b1": jnp.zeros((N_ODE_STEPS, hidden), dtype=jnp.float64),
        "w2": jnp.zeros((N_ODE_STEPS, hidden, 2 * dim), dtype=jnp.float64),
        "b2": jnp.zeros((N_ODE_STEPS, 2 * dim), dtype=jnp.float64),
    }


def _forward_trajectory(
    params: dict,
    z: jax.Array,
    masks: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Integrate the 4-step curl-gauge flow via lax.scan; returns (x1, logdet, x_mids)."""
    x0, ld0 = _radial_forward(z, params["raw_gamma"])
    xs = (
        masks,
        params["a"],
        params["b"],
        params["alpha"],
        params["w1"],
        params["b1"],
        params["w2"],
        params["b2"],
    )

    def step_fn(carry, step_in):
        x, ld = carry
        mask, a, b, alpha, w1, b1, w2, b2 = step_in
        x_mid_in = x
        x, ld_lin = _block2_lin_step(x, a, b, alpha, DT, inverse=False)
        x, ld_coup = _coup_step(x, mask, w1, b1, w2, b2, DT, inverse=False)
        return (x, ld + ld_lin + ld_coup), 0.5 * (x_mid_in + x)

    (x1, total_logdet), x_mids = jax.lax.scan(step_fn, (x0, ld0), xs)
    return x1, total_logdet, x_mids


def _inverse_log_q(
    params: dict,
    x: jax.Array,
    masks: jax.Array,
) -> jax.Array:
    """Exact normalized log q(x) via exact 4-step reverse scan and exact log-det."""
    dim = x.shape[-1]
    xs = (
        masks,
        params["a"],
        params["b"],
        params["alpha"],
        params["w1"],
        params["b1"],
        params["w2"],
        params["b2"],
    )

    def inv_step_fn(carry, step_in):
        cur, ld = carry
        mask, a, b, alpha, w1, b1, w2, b2 = step_in
        cur, ld_coup = _coup_step(cur, mask, w1, b1, w2, b2, DT, inverse=True)
        cur, ld_lin = _block2_lin_step(cur, a, b, alpha, DT, inverse=True)
        return (cur, ld + ld_lin + ld_coup), None

    (cur, total_logdet), _ = jax.lax.scan(
        inv_step_fn, (x, jnp.zeros(x.shape[:-1], dtype=x.dtype)), xs, reverse=True
    )
    z, ld_rad = _radial_inverse(cur, params["raw_gamma"])
    total_logdet = total_logdet + ld_rad
    log_p0 = -0.5 * jnp.sum(z * z, axis=-1) - 0.5 * dim * jnp.log(2.0 * jnp.pi)
    return log_p0 - total_logdet


def _log_p0(x: jax.Array) -> jax.Array:
    dim = x.shape[-1]
    return -0.5 * jnp.sum(x * x, axis=-1) - 0.5 * dim * jnp.log(2.0 * jnp.pi)


def build_flow(
    counted_target: MeteredTarget,
    dim: int,
    seed: int = 0,
) -> tuple[Callable[[int, int], np.ndarray], Callable[[np.ndarray], np.ndarray], int]:
    """Train a 4-step Curl-Gauge Liouville Flow using only MeteredTarget public API."""
    masks = _make_masks(dim)
    t_mids = jnp.asarray((np.arange(N_ODE_STEPS) + 0.5) * DT, dtype=jnp.float64)

    # ---- 1. Short zero-sample warm start via compiled Adam ascent ------------
    vg_batch = jax.jit(jax.vmap(counted_target.value_and_grad))
    rng = np.random.default_rng(1000 + 31 * int(seed))
    n_starts = 8
    x_init = rng.normal(0.0, 1.5, size=(n_starts, dim))
    m_opt = np.zeros_like(x_init)
    v_opt = np.zeros_like(x_init)
    for t in range(1, 26):
        _, g = vg_batch(jnp.asarray(x_init))
        g_np = np.asarray(g, dtype=np.float64)
        g_np = np.where(np.isfinite(g_np), np.clip(g_np, -20.0, 20.0), 0.0)
        m_opt = 0.9 * m_opt + 0.1 * g_np
        v_opt = 0.999 * v_opt + 0.001 * (g_np * g_np)
        x_init = x_init + 0.1 * (m_opt / (1.0 - 0.9**t)) / (
            np.sqrt(v_opt / (1.0 - 0.999**t)) + 1e-8
        )

    lp_modes, _ = vg_batch(jnp.asarray(x_init))
    lp_modes_np = np.asarray(lp_modes, dtype=np.float64)
    best_idx = int(np.argmax(lp_modes_np))
    mu0 = x_init[best_idx]

    probe_z = rng.normal(0.0, 0.15, size=(24, dim))
    _, gp = vg_batch(jnp.asarray(mu0[None, :] + probe_z))
    _, gm = vg_batch(jnp.asarray(mu0[None, :] - probe_z))
    diff_g = np.asarray(gm - gp, dtype=np.float64)
    curv = np.mean((probe_z * diff_g) / (2.0 * np.maximum(probe_z * probe_z, 1e-4)), axis=0)
    sd0 = np.clip(1.0 / np.sqrt(np.clip(curv, 1e-4, 1e6)), 0.01, 15.0)
    mode_spread = np.std(x_init, axis=0)
    sd0 = np.maximum(sd0, np.clip(mode_spread, 0.05, 4.0))
    mu_center = np.mean(x_init[lp_modes_np >= np.max(lp_modes_np) - 10.0], axis=0)

    params0 = _init_params(dim, seed=2025 + int(seed), init_mu=mu_center, init_log_sd=np.log(sd0))

    # ---- 2. Single compiled jax.lax.scan training loop -----------------------
    n_iters = 130
    batch_rkl = 128
    batch_pde = 24
    scale_dim = float(max(dim, 1))

    rem_budget = (counted_target.max_evals or 50_000) - counted_target.total_calls - 2048
    cost_per_iter = batch_rkl + N_ODE_STEPS * batch_pde
    n_iters = int(max(20, min(n_iters, rem_budget // cost_per_iter)))

    def _slice_pde_loss(xk, lpk, gk, t_val, mask, a, b, alpha, w1, b1, w2, b2):
        v_lin, div_lin = _lin_velocity(xk, a, b, alpha)
        v_coup, div_coup = _coup_velocity(xk, mask, w1, b1, w2, b2)
        v_tot = v_lin + v_coup
        div_tot = div_lin + div_coup
        lp0 = _log_p0(xk)
        grad_pi_t = (1.0 - t_val) * (-xk) + t_val * gk
        res = (lpk - lp0) + div_tot + jnp.sum(grad_pi_t * v_tot, axis=-1)
        res_c = (res - jnp.mean(res)) / scale_dim
        huber = jnp.where(
            jnp.abs(res_c) < 5.0,
            0.5 * res_c * res_c,
            5.0 * (jnp.abs(res_c) - 2.5),
        )
        return jnp.mean(huber)

    _vmap_pde = jax.vmap(_slice_pde_loss)

    def _train_scan(init_params: dict, key: jax.Array):
        m0 = jax.tree.map(jnp.zeros_like, init_params)
        v0 = jax.tree.map(jnp.zeros_like, init_params)
        init_carry = (init_params, m0, v0, init_params, jnp.float64(1e30), key)
        iters = jnp.arange(1, n_iters + 1, dtype=jnp.float64)

        def body(carry, step_f):
            p, mt, vt, best_p, best_loss, rng_key = carry
            rng_key, k1, k2 = jax.random.split(rng_key, 3)
            z_rkl = jax.random.normal(k1, (batch_rkl, dim), dtype=jnp.float64)
            z_pde = jax.random.normal(k2, (batch_pde, dim), dtype=jnp.float64)

            # 1) Collocation states along the 4-step trajectory (zero target samples)
            _, _, x_mids = _forward_trajectory(p, z_pde, masks)
            x_mids = jax.lax.stop_gradient(x_mids)
            x_flat = x_mids.reshape(N_ODE_STEPS * batch_pde, dim)
            lp_flat, grad_flat = jax.vmap(counted_target.value_and_grad)(x_flat)
            lp_mids = jnp.where(jnp.isfinite(lp_flat), lp_flat, -1e6).reshape(
                N_ODE_STEPS, batch_pde
            )
            grad_mids = jnp.where(
                jnp.isfinite(grad_flat), jnp.clip(grad_flat, -1e3, 1e3), 0.0
            ).reshape(N_ODE_STEPS, batch_pde, dim)

            def joint_loss(par):
                x1, logdet, _ = _forward_trajectory(par, z_rkl, masks)
                lp1 = jax.vmap(counted_target.log_prob)(x1)
                log_q1 = _log_p0(z_rkl) - logdet
                rkl = jnp.mean(log_q1 - lp1) / scale_dim

                pde_losses = _vmap_pde(
                    x_mids,
                    lp_mids,
                    grad_mids,
                    t_mids,
                    masks,
                    par["a"],
                    par["b"],
                    par["alpha"],
                    par["w1"],
                    par["b1"],
                    par["w2"],
                    par["b2"],
                )
                pde_loss = jnp.mean(pde_losses)
                l2_reg = (
                    jnp.sum(par["w2"] ** 2)
                    + jnp.sum(par["b2"] ** 2)
                    + jnp.sum(par["alpha"] ** 2)
                ) / scale_dim
                return rkl + 0.15 * pde_loss + 1e-3 * l2_reg, rkl

            (_, rkl_val), g = jax.value_and_grad(joint_loss, has_aux=True)(p)

            sq_norms = jax.tree.leaves(jax.tree.map(lambda x: jnp.sum(x * x), g))
            gnorm = jnp.sqrt(jnp.sum(jnp.stack(sq_norms)) + 1e-12)
            clip_coef = jnp.minimum(1.0, 5.0 / gnorm)
            g_clean = jax.tree.map(
                lambda x: jnp.where(jnp.isfinite(x), x * clip_coef, 0.0), g
            )

            b1, b2, eps = 0.9, 0.99, 1e-8
            mt = jax.tree.map(lambda m, gi: b1 * m + (1.0 - b1) * gi, mt, g_clean)
            vt = jax.tree.map(lambda v, gi: b2 * v + (1.0 - b2) * (gi * gi), vt, g_clean)
            bc1 = 1.0 - b1**step_f
            bc2 = 1.0 - b2**step_f
            lr = 0.03 * (0.08 + 0.92 * 0.5 * (1.0 + jnp.cos(jnp.pi * (step_f - 1.0) / n_iters)))
            p_next = jax.tree.map(
                lambda pi, m, v: pi - lr * (m / bc1) / (jnp.sqrt(v / bc2) + eps),
                p,
                mt,
                vt,
            )

            improved = jnp.isfinite(rkl_val) & (rkl_val < best_loss)
            best_p = jax.tree.map(lambda a, b: jnp.where(improved, a, b), p, best_p)
            best_loss = jnp.where(improved, rkl_val, best_loss)
            return (p_next, mt, vt, best_p, best_loss, rng_key), None

        (_, _, _, best_p, _, _), _ = jax.lax.scan(body, init_carry, iters)
        return best_p

    final_params = jax.jit(_train_scan)(params0, jax.random.PRNGKey(42 + int(seed)))

    @jax.jit
    def _sample_jit(z: jax.Array) -> jax.Array:
        x1, _, _ = _forward_trajectory(final_params, z, masks)
        return x1

    @jax.jit
    def _log_q_jit(x: jax.Array) -> jax.Array:
        return _inverse_log_q(final_params, x, masks)

    def sample_fn(n_samples: int, samp_seed: int = 0) -> np.ndarray:
        local_rng = np.random.default_rng(int(samp_seed))
        z = local_rng.standard_normal((int(n_samples), dim))
        return np.asarray(_sample_jit(jnp.asarray(z, dtype=jnp.float64)), dtype=np.float64)

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        return np.asarray(_log_q_jit(jnp.asarray(x_arr, dtype=jnp.float64)), dtype=np.float64)

    return sample_fn, log_q_fn, N_ODE_STEPS
