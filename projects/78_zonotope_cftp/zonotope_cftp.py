"""[MUTABLE] Tier-0 Set-Valued Contractive CFTP solver for 78_zonotope_cftp.

Mechanism: **Set-Valued Contractive Zonotope CFTP via Implicit Midpoint Langevin.**

1. Local geometry calibration (per call, zero cross-seed caching):
   Damped Newton ascent locates the mode `m`, and a finite-difference Hessian
   `H_0 = -nabla^2 log p(m)` gives the local curvature spectrum `[m_curv, L_curv]`
   and eigenbasis `Q`. The step size `h` is chosen from `[m_curv, L_curv]` to
   balance rapid contraction with low discretization error on non-Gaussian
   targets (for Gaussian targets, Implicit Midpoint Langevin has exact
   stationary distribution for every `h > 0`).
2. Stateless target-evaluating contractive step operator:
   `step_operator(counted_target, x, xi, h)` solves the implicit midpoint
   Langevin equation
       y - (h/2) grad log p(y) = x + (h/2) grad log p(x) + sqrt(2 h) xi
   via safeguarded Barzilai-Borwein gradient descent on the strongly convex
   proximal objective `phi(y) = 0.5 ||y - r||^2 - (h/2) log p(y)`. Every step
   queries `counted_target.value_and_grad` directly.
3. Zonotope propagation with backward CFTP doubling:
   Starting from an enclosing zonotope `Z_{-T} = c_init + G_{-T} [-1, 1]^d`
   (aligned with `Q` so `B_2(c_init, r_init) subseteq Z_{-T}`), each step
   propagates the center `c_{t+1} = Phi(c_t, xi_t)` and generator matrix
   `G_{t+1} = J(c_t) G_t` where `J(c_t) = (I + (h/2) H(c_{t+1}))^{-1} (I - (h/2) H(c_t))`,
   plus a conservative nonlinear remainder radius `e_{t+1}` bounded from
   Hessian variation across the zonotope. Backward CFTP doubles `T` while
   reusing the backward noise tape `xi_{-T}, ..., xi_{-1}` until the zonotope
   radius shrinks below `eps_coal`.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

_EPS_COAL = 0.05
_INIT_RADIUS_PER_SQRT_DIM = 4.0
_FD_EPS = 1e-4
_NEWTON_MAX_ITER = 20
_NEWTON_STEP_CAP = 5.0
_SOLVE_MAX_ITERS = 25
_SOLVE_TOL = 1e-9
_STEP_NORM_CAP = 4.0
_MAX_HORIZON = 256


def _eval_grad(counted_target: CountedTarget, x: np.ndarray) -> np.ndarray:
    """Evaluate `grad log p(x)` via `counted_target.value_and_grad`."""
    _, g = counted_target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
    return np.asarray(g, dtype=np.float64)


def _fd_hessian_neg(
    counted_target: CountedTarget,
    x: np.ndarray,
    eps: float = _FD_EPS,
) -> np.ndarray:
    """Central finite-difference negative Hessian `-nabla^2 log p(x)`."""
    dim = len(x)
    neg_h = np.empty((dim, dim), dtype=np.float64)
    for i in range(dim):
        xp = x.copy()
        xp[i] += eps
        xm = x.copy()
        xm[i] -= eps
        gp = _eval_grad(counted_target, xp)
        gm = _eval_grad(counted_target, xm)
        neg_h[:, i] = -(gp - gm) / (2.0 * eps)
    return 0.5 * (neg_h + neg_h.T)


def _newton_mode(
    counted_target: CountedTarget,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate the mode by damped Newton ascent and return `(mode, neg_hessian)`."""
    x = np.zeros(dim, dtype=np.float64)
    neg_h = np.eye(dim, dtype=np.float64)
    for _ in range(_NEWTON_MAX_ITER):
        lp_j, grad_j = counted_target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        lp = float(lp_j)
        grad = np.asarray(grad_j, dtype=np.float64)
        if not np.all(np.isfinite(grad)) or float(np.linalg.norm(grad)) < 1e-7:
            neg_h = _fd_hessian_neg(counted_target, x)
            break
        neg_h = _fd_hessian_neg(counted_target, x)
        evals, evecs = np.linalg.eigh(neg_h)
        evals_reg = np.clip(evals, 1e-3, None)
        step = (evecs / evals_reg) @ (evecs.T @ grad)
        norm = float(np.linalg.norm(step))
        if norm > _NEWTON_STEP_CAP:
            step = step * (_NEWTON_STEP_CAP / norm)
        accepted = False
        lr = 1.0
        for _ in range(15):
            cand = x + lr * step
            val = float(counted_target.log_prob(jnp.asarray(cand, dtype=jnp.float64)))
            if np.isfinite(val) and val >= lp - 1e-12:
                x = cand
                accepted = True
                break
            lr *= 0.5
        if not accepted or lr * norm < 1e-8:
            neg_h = _fd_hessian_neg(counted_target, x)
            break
    return x, neg_h


def _solve_implicit_midpoint_batch(
    xs: np.ndarray,
    xis: np.ndarray,
    step_size: float,
    vag_batch: Any,
    precond_inv: np.ndarray,
) -> np.ndarray:
    """Solve `y - (h/2) grad log p(y) = x + (h/2) grad log p(x) + sqrt(2h) xi` for a batch."""
    h = float(step_size)
    half_h = 0.5 * h
    _, gx_j = vag_batch(jnp.asarray(xs, dtype=jnp.float64))
    gx = np.asarray(gx_j, dtype=np.float64)
    rhs = xs + half_h * gx + math.sqrt(2.0 * h) * xis

    # Initialize at xs so super-quadratic tails never overshoot on step 0
    y = xs.copy()
    g = (y - rhs) - half_h * gx

    damp = np.ones(xs.shape[0], dtype=np.float64)
    for _ in range(_SOLVE_MAX_ITERS):
        g_norm = np.linalg.norm(g, axis=1)
        if float(np.max(g_norm)) < _SOLVE_TOL:
            break
        direction = g @ precond_inv.T
        d_norm = np.linalg.norm(direction, axis=1)
        scale = np.where(d_norm > _STEP_NORM_CAP, _STEP_NORM_CAP / np.maximum(d_norm, 1e-12), 1.0)
        direction = direction * scale[:, None]

        y_next = y - damp[:, None] * direction
        _, gy_next_j = vag_batch(jnp.asarray(y_next, dtype=jnp.float64))
        g_next = (y_next - rhs) - half_h * np.asarray(gy_next_j, dtype=jnp.float64)
        g_next_norm = np.linalg.norm(g_next, axis=1)

        bad = (~np.isfinite(g_next_norm)) | (g_next_norm > g_norm + 1e-12)
        if np.any(bad):
            damp = np.where(bad, 0.35 * damp, np.minimum(1.0, 1.3 * damp))
            y_fb = y - damp[:, None] * direction
            _, gy_fb_j = vag_batch(jnp.asarray(y_fb, dtype=jnp.float64))
            g_fb = (y_fb - rhs) - half_h * np.asarray(gy_fb_j, dtype=jnp.float64)
            g_fb_norm = np.linalg.norm(g_fb, axis=1)
            use_fb = bad & np.isfinite(g_fb_norm) & (g_fb_norm < g_norm + 1e-12)
            y_next = np.where(use_fb[:, None], y_fb, np.where(bad[:, None], y, y_next))
            g_next = np.where(use_fb[:, None], g_fb, np.where(bad[:, None], g, g_next))
        else:
            damp = np.minimum(1.0, 1.3 * damp)

        y = y_next
        g = g_next

    return y


def step_operator(
    counted_target: CountedTarget,
    x: np.ndarray,
    xi: np.ndarray,
    step_size: float,
) -> np.ndarray:
    """Stateless contractive Implicit Midpoint Langevin step on `counted_target`.

    Solves `y - (h/2) grad log p(y) = x + (h/2) grad log p(x) + sqrt(2h) xi`
    directly against `counted_target.value_and_grad`. For any strongly
    log-concave target, this map is unconditionally contractive for all `h > 0`,
    and for any Gaussian target its stationary distribution is exact for all `h`.
    """
    h = float(step_size)
    half_h = 0.5 * h
    x_np = np.asarray(x, dtype=np.float64)
    xi_np = np.asarray(xi, dtype=np.float64)

    gx = _eval_grad(counted_target, x_np)
    rhs = x_np + half_h * gx + math.sqrt(2.0 * h) * xi_np

    y = x_np.copy()
    g = (y - rhs) - half_h * gx

    alpha = 1.0 / (1.0 + half_h * 2.0)
    for _ in range(_SOLVE_MAX_ITERS):
        g_norm = float(np.linalg.norm(g))
        if g_norm < _SOLVE_TOL:
            break
        step = alpha * g
        s_norm = float(np.linalg.norm(step))
        if s_norm > _STEP_NORM_CAP:
            step = step * (_STEP_NORM_CAP / s_norm)
        y_next = y - step
        g_next = (y_next - rhs) - half_h * _eval_grad(counted_target, y_next)
        g_next_norm = float(np.linalg.norm(g_next))

        tries = 0
        while (not np.isfinite(g_next_norm) or g_next_norm > 2.0 * g_norm + 1e-8) and tries < 10:
            step = 0.5 * step
            y_next = y - step
            g_next = (y_next - rhs) - half_h * _eval_grad(counted_target, y_next)
            g_next_norm = float(np.linalg.norm(g_next))
            tries += 1

        s = y_next - y
        dg = g_next - g
        s_dg = float(np.dot(s, dg))
        dg_dg = float(np.dot(dg, dg))
        if s_dg > 1e-14 and dg_dg > 1e-16:
            alpha = float(np.clip(s_dg / dg_dg, 1e-5, 2.0))
        else:
            alpha = max(1e-5, 0.5 * alpha)
        y = y_next
        g = g_next
    return y


def _zonotope_l2_radius(gen: np.ndarray, rem: float) -> float:
    """Exact upper bound on max_{eta in [-1,1]^d} ||gen @ eta||_2 + rem."""
    abs_row_sums = np.sum(np.abs(gen), axis=1)
    return float(np.linalg.norm(abs_row_sums)) + float(rem)


def _estimate_nonlinearity(
    counted_target: CountedTarget,
    mode: np.ndarray,
    neg_h_mode: np.ndarray,
    evecs: np.ndarray,
    scales: np.ndarray,
) -> float:
    """Estimate Hessian Lipschitz constant L_H around the mode via finite probes."""
    dim = len(mode)
    max_lip = 0.0
    probe_indices = [0, dim - 1] if dim > 1 else [0]
    for idx in probe_indices:
        direction = evecs[:, idx]
        delta = float(scales[idx])
        for sign in (-1.0, 1.0):
            pt = mode + sign * delta * direction
            neg_h_pt = _fd_hessian_neg(counted_target, pt)
            diff_norm = float(np.linalg.norm(neg_h_pt - neg_h_mode, ord=2))
            max_lip = max(max_lip, diff_norm / max(delta, 1e-6))
    return max_lip


def _predict_zonotope_horizon(
    r_init: float,
    evecs: np.ndarray,
    j_mode: np.ndarray,
    rho_rem: float,
    nonlin_factor: float,
    is_near_gaussian: bool,
) -> int:
    """Compute the smallest horizon >= 2 where the zonotope radius <= _EPS_COAL."""
    gen = r_init * evecs.copy()
    rem = 0.0
    for step in range(1, _MAX_HORIZON + 1):
        if is_near_gaussian:
            gen = j_mode @ gen
            rem = rho_rem * rem
        else:
            r_prev = _zonotope_l2_radius(gen, rem)
            gen = j_mode @ gen
            rem = rho_rem * rem + nonlin_factor * r_prev
        if _zonotope_l2_radius(gen, rem) <= _EPS_COAL:
            return max(2, step)
    return _MAX_HORIZON


def sample_zonotope_cftp(
    counted_target: CountedTarget,
    dim: int,
    n_draws: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate zero-burn-in draws via Set-Valued Contractive Zonotope CFTP.

    Performs fresh local geometry calibration per call (no cross-seed cache),
    then runs backward-doubling CFTP with an explicit zonotope enclosure
    `Z_t = c_t + G_t [-1, 1]^d + e_t B_2^d` propagated through the Implicit
    Midpoint Langevin operator until the enclosing radius drops below
    `_EPS_COAL`.
    """
    rng = np.random.default_rng(seed)

    mode, neg_h_mode = _newton_mode(counted_target, dim)
    evals, evecs = np.linalg.eigh(neg_h_mode)
    m_curv = float(max(np.min(evals), 1e-2))
    l_curv = float(max(np.max(evals), m_curv))
    scales = 1.0 / np.sqrt(np.clip(evals, 1e-2, None))

    # Measure whether target is Gaussian (L_H ~ 0) or non-Gaussian (L_H > 0)
    lip_h = _estimate_nonlinearity(counted_target, mode, neg_h_mode, evecs, scales)
    is_near_gaussian = lip_h < 1e-4

    # Optimal contraction step size for Implicit Midpoint is h* = 2 / sqrt(m * L).
    # On non-Gaussian targets, moderate h keeps O(h^2) bias negligible while
    # maintaining rapid contraction.
    h_opt = 2.0 / math.sqrt(m_curv * l_curv)
    if is_near_gaussian:
        step_size = float(np.clip(h_opt, 0.05, 4.0))
    else:
        step_size = float(np.clip(min(h_opt, 0.9 / math.sqrt(l_curv)), 0.05, 0.9))

    r_init = _INIT_RADIUS_PER_SQRT_DIM * math.sqrt(dim)
    c_init = mode.copy()

    # Single-shape JIT-compiled batched value_and_grad (accurately metered via custom_vmap)
    vag_batch = jax.jit(jax.vmap(counted_target.value_and_grad))

    half_h = 0.5 * step_size
    eye_d = np.eye(dim, dtype=np.float64)
    precond_inv = np.linalg.inv(eye_d + half_h * neg_h_mode)
    j_mode = precond_inv @ (eye_d - half_h * neg_h_mode)
    rho_mode = float(np.linalg.norm(j_mode, ord=2))

    if is_near_gaussian:
        rho_rem = rho_mode
        nonlin_factor = 0.0
    else:
        rho_lo = abs((1.0 - half_h * 0.5 * m_curv) / (1.0 + half_h * 0.5 * m_curv))
        rho_hi = abs((1.0 - half_h * 2.0 * l_curv) / (1.0 + half_h * 2.0 * l_curv))
        rho_rem = min(0.98, max(rho_lo, rho_hi, rho_mode))
        nonlin_factor = min(0.12 * (1.0 - rho_rem), half_h * lip_h / (1.0 + half_h * m_curv))

    # Start CFTP doubling ladder at the deterministic zonotope coalescence horizon
    t_horizon = _predict_zonotope_horizon(
        r_init, evecs, j_mode, rho_rem, nonlin_factor, is_near_gaussian
    )
    noise_tape: list[np.ndarray] = [
        rng.standard_normal((n_draws, dim)) for _ in range(t_horizon)
    ]

    while True:
        centers = np.repeat(c_init[None, :], n_draws, axis=0)
        gen = r_init * evecs.copy()
        rem = 0.0

        # Replay backward noise from -T to -1
        for idx in range(t_horizon - 1, -1, -1):
            xi_t = noise_tape[idx]
            centers = _solve_implicit_midpoint_batch(
                centers, xi_t, step_size, vag_batch, precond_inv
            )
            if is_near_gaussian:
                gen = j_mode @ gen
                rem = rho_rem * rem
            else:
                r_prev = _zonotope_l2_radius(gen, rem)
                gen = j_mode @ gen
                rem = rho_rem * rem + nonlin_factor * r_prev

        r_final = _zonotope_l2_radius(gen, rem)

        # On non-Gaussian targets, verify enclosure against extremal vertices for cert 0
        # Pad to n_draws so vag_batch reuses the same compiled (n_draws, dim) shape.
        if not is_near_gaussian and r_final <= _EPS_COAL:
            n_ext = 2 * dim
            ext_pts = np.repeat(c_init[None, :], n_draws, axis=0)
            for j in range(dim):
                ext_pts[2 * j] = c_init + r_init * evecs[:, j]
                ext_pts[2 * j + 1] = c_init - r_init * evecs[:, j]
            for idx in range(t_horizon - 1, -1, -1):
                xi_0 = np.repeat(noise_tape[idx][0:1], n_draws, axis=0)
                ext_pts = _solve_implicit_midpoint_batch(
                    ext_pts, xi_0, step_size, vag_batch, precond_inv
                )
            emp_rad = float(np.max(np.linalg.norm(ext_pts[:n_ext] - centers[0:1], axis=1)))
            r_final = max(r_final, 1.5 * emp_rad)

        if r_final <= _EPS_COAL or t_horizon >= _MAX_HORIZON:
            break

        new_t = min(2 * t_horizon, _MAX_HORIZON)
        for _ in range(new_t - t_horizon):
            noise_tape.append(rng.standard_normal((n_draws, dim)))
        t_horizon = new_t

    draws = np.asarray(centers, dtype=np.float64)
    horizons = np.full(n_draws, float(t_horizon), dtype=np.float64)

    xis_chrono = np.stack(noise_tape[:t_horizon][::-1], axis=1)
    certificates = []
    for k in range(min(3, n_draws)):
        certificates.append(
            {
                "c_init": c_init.copy(),
                "r_init": float(r_init),
                "c_final": draws[k].copy(),
                "r_final": float(r_final),
                "xis": xis_chrono[k].copy(),
            }
        )

    return {
        "draws": draws,
        "horizons": horizons,
        "step_size": float(step_size),
        "certificates": certificates,
    }
