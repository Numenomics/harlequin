"""
projects/109_crown_os_star/crown_os_star.py
Project #109: CROWN-Accelerated Piecewise-Tilted OS* Exact Sampler (Tier 0).
Requires: jax_enable_x64=True for certified sound bounds and exact rejection.
"""

from __future__ import annotations

from typing import Any, Callable
import weakref

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, log_ndtr
from scipy.special import ndtr as sp_ndtr
from scipy.special import ndtri as sp_ndtri

import shared  # noqa: F401  # Ensures jax_enable_x64=True

assert jax.config.jax_enable_x64, (
    "crown_os_star.py requires jax_enable_x64=True for sound CROWN envelopes."
)

SOUND_EPS = 1e-12

LINEAR_PRIMS = {
    "add",
    "sub",
    "neg",
    "reduce_sum",
    "broadcast_in_dim",
    "reshape",
    "squeeze",
    "transpose",
    "slice",
    "concatenate",
    "convert_element_type",
}

_BOUNDER_CACHE: weakref.WeakKeyDictionary[Any, dict[int, Callable]] = weakref.WeakKeyDictionary()


# =============================================================================
# 1. Exact Elementwise & Bilinear Linear Relaxations (Soundness-Padded)
# =============================================================================


def _pad_bounds(lb_a, lb_b, ub_a, ub_b):
    pad_u = SOUND_EPS * (1.0 + jnp.abs(ub_b))
    pad_l = SOUND_EPS * (1.0 + jnp.abs(lb_b))
    return lb_a, lb_b - pad_l, ub_a, ub_b + pad_u


def _relax_convex(fn, dfn, l: jax.Array, u: jax.Array):
    """Exact secant upper bound, midpoint-tangent lower bound for convex fn."""
    m = 0.5 * (l + u)
    fl, fu, fm = fn(l), fn(u), fn(m)
    width = u - l
    slope_sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))
    ub_b = jnp.maximum(fl - slope_sec * l, fu - slope_sec * u)
    lb_a = dfn(m)
    lb_b = fm - lb_a * m
    return _pad_bounds(lb_a, lb_b, slope_sec, ub_b)


def _relax_concave(fn, dfn, l: jax.Array, u: jax.Array):
    """Exact midpoint-tangent upper bound, secant lower bound for concave fn."""
    m = 0.5 * (l + u)
    fl, fu, fm = fn(l), fn(u), fn(m)
    width = u - l
    slope_sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))
    lb_b = jnp.minimum(fl - slope_sec * l, fu - slope_sec * u)
    ub_a = dfn(m)
    ub_b = fm - ub_a * m
    return _pad_bounds(slope_sec, lb_b, ub_a, ub_b)


def _relax_relu(l: jax.Array, u: jax.Array):
    """Exact tightest ReLU triangle relaxation (convex)."""
    width = u - l
    ub_a = jnp.where(u <= 0.0, 0.0, jnp.where(l >= 0.0, 1.0, u / jnp.maximum(width, 1e-12)))
    ub_b = jnp.where((l < 0.0) & (u > 0.0), -ub_a * l, 0.0)
    lb_a = jnp.where(u <= 0.0, 0.0, jnp.where(l >= 0.0, 1.0, jnp.where(u > -l, 1.0, 0.0)))
    lb_b = jnp.zeros_like(l)
    return _pad_bounds(lb_a, lb_b, ub_a, ub_b)


def _relax_tanh(l: jax.Array, u: jax.Array):
    """Exact S-shaped relaxation for tanh(v): convex on v <= 0, concave on v >= 0."""
    fn = jnp.tanh
    dfn = lambda x: 1.0 - jnp.tanh(x) ** 2
    fl, fu = fn(l), fn(u)
    m = 0.5 * (l + u)
    width = u - l
    sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))

    def _solve_upper_root(lo_init, hi_init):
        def _bisect(_, state):
            a, b = state
            mid = 0.5 * (a + b)
            val = fn(mid) - fl - dfn(mid) * (mid - l)
            return jnp.where(val <= 0.0, mid, a), jnp.where(val <= 0.0, b, mid)

        a_f, b_f = jax.lax.fori_loop(0, 18, _bisect, (lo_init, hi_init))
        return 0.5 * (a_f + b_f)

    def _solve_lower_root(lo_init, hi_init):
        def _bisect(_, state):
            a, b = state
            mid = 0.5 * (a + b)
            val = fu - fn(mid) - dfn(mid) * (u - mid)
            return jnp.where(val > 0.0, mid, a), jnp.where(val > 0.0, b, mid)

        a_f, b_f = jax.lax.fori_loop(0, 18, _bisect, (lo_init, hi_init))
        return 0.5 * (a_f + b_f)

    t_u = _solve_upper_root(jnp.zeros_like(u), jnp.maximum(u, 0.0))
    t_l = _solve_lower_root(jnp.minimum(l, 0.0), jnp.zeros_like(l))

    use_sec_u = (u <= 0.0) | ((l < 0.0) & (u > 0.0) & (dfn(u) >= sec))
    use_tan_mid_u = l >= 0.0
    ub_a = jnp.where(use_tan_mid_u, dfn(m), jnp.where(use_sec_u, sec, dfn(t_u)))
    t_u_eval = jnp.where(use_tan_mid_u, m, t_u)
    ub_b = jnp.maximum(jnp.maximum(fl - ub_a * l, fu - ub_a * u), fn(t_u_eval) - ub_a * t_u_eval)

    use_sec_l = (l >= 0.0) | ((l < 0.0) & (u > 0.0) & (dfn(l) >= sec))
    use_tan_mid_l = u <= 0.0
    lb_a = jnp.where(use_tan_mid_l, dfn(m), jnp.where(use_sec_l, sec, dfn(t_l)))
    t_l_eval = jnp.where(use_tan_mid_l, m, t_l)
    lb_b = jnp.minimum(jnp.minimum(fl - lb_a * l, fu - lb_a * u), fn(t_l_eval) - lb_a * t_l_eval)
    return _pad_bounds(lb_a, lb_b, ub_a, ub_b)


# =============================================================================
# 2. JAXPR Forward IBP + Backward CROWN Linear Bound Propagator
# =============================================================================


def _is_literal(v: Any) -> bool:
    return hasattr(v, "val")


def _forward_ibp_eqn(eqn, env_l: dict, env_u: dict) -> tuple[jax.Array, jax.Array]:
    """Certified forward interval bounds [l_out, u_out] for one jaxpr equation."""
    prim = eqn.primitive.name
    params = eqn.params

    def get_lu(v):
        if _is_literal(v):
            arr = jnp.asarray(v.val, dtype=jnp.float64)
            return arr, arr
        return env_l[v], env_u[v]

    if prim in {
        "broadcast_in_dim",
        "reshape",
        "squeeze",
        "transpose",
        "slice",
        "concatenate",
        "reduce_sum",
        "convert_element_type",
    }:
        ls = [get_lu(v)[0] for v in eqn.invars]
        us = [get_lu(v)[1] for v in eqn.invars]
        return eqn.primitive.bind(*ls, **params), eqn.primitive.bind(*us, **params)

    if prim == "add":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return l1 + l2, u1 + u2
    if prim == "sub":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return l1 - u2, u1 - l2
    if prim == "neg":
        l1, u1 = get_lu(eqn.invars[0])
        return -u1, -l1
    if prim == "mul":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        corners = jnp.stack([l1 * l2, l1 * u2, u1 * l2, u1 * u2], axis=0)
        return jnp.min(corners, axis=0), jnp.max(corners, axis=0)
    if prim == "div":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        inv_l2, inv_u2 = 1.0 / u2, 1.0 / l2
        corners = jnp.stack([l1 * inv_l2, l1 * inv_u2, u1 * inv_l2, u1 * inv_u2], axis=0)
        return jnp.min(corners, axis=0), jnp.max(corners, axis=0)
    if prim == "dot_general":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        m1, r1 = 0.5 * (l1 + u1), 0.5 * (u1 - l1)
        m2, r2 = 0.5 * (l2 + u2), 0.5 * (u2 - l2)
        m_out = eqn.primitive.bind(m1, m2, **params)
        r_out = (
            eqn.primitive.bind(r1, jnp.abs(m2), **params)
            + eqn.primitive.bind(jnp.abs(m1), r2, **params)
            + eqn.primitive.bind(r1, r2, **params)
        )
        return m_out - r_out, m_out + r_out

    l1, u1 = get_lu(eqn.invars[0])
    if prim in {"exp", "log", "log1p", "sqrt", "tanh"}:
        return eqn.primitive.bind(l1, **params), eqn.primitive.bind(u1, **params)
    if prim == "integer_pow" and params["y"] == 2:
        crosses = (l1 < 0.0) & (u1 > 0.0)
        lo = jnp.where(crosses, 0.0, jnp.minimum(l1**2, u1**2))
        hi = jnp.maximum(l1**2, u1**2)
        return lo, hi
    if prim == "max":
        l2, u2 = get_lu(eqn.invars[1])
        return jnp.maximum(l1, l2), jnp.maximum(u1, u2)

    raise NotImplementedError(f"IBP primitive not supported: {prim}")


def make_crown_bounder(o_fn: Callable[[jax.Array], jax.Array], dim: int):
    """
    Traces o_fn once into a flat ClosedJaxpr and returns a JIT-compiled function:
        crown_bound(l_box, u_box, sign=1.0) -> (a_B[d], c_B)
    where sign=+1.0 yields certified upper bound o(x) <= a_B^T x + c_B for all x in [l, u].
    """
    per_fn = _BOUNDER_CACHE.get(o_fn)
    if per_fn is not None and dim in per_fn:
        return per_fn[dim]

    closed = jax.make_jaxpr(o_fn)(jnp.zeros((dim,), dtype=jnp.float64))
    jaxpr = closed.jaxpr
    consts = closed.consts
    assert len(jaxpr.invars) == 1 and len(jaxpr.outvars) == 1

    const_map = dict(zip(jaxpr.constvars, consts))
    if _is_literal(jaxpr.outvars[0]) or jaxpr.outvars[0] in const_map:
        raw_val = jaxpr.outvars[0].val if _is_literal(jaxpr.outvars[0]) else const_map[jaxpr.outvars[0]]
        const_val = float(jnp.asarray(raw_val, dtype=jnp.float64))

        @jax.jit
        def _const_bound(
            l_box: jax.Array, u_box: jax.Array, sign: float = 1.0
        ) -> tuple[jax.Array, jax.Array]:
            c_out = jnp.asarray(sign * const_val, dtype=jnp.float64)
            return jnp.zeros((dim,), dtype=jnp.float64), c_out + SOUND_EPS * (1.0 + jnp.abs(c_out))

        _BOUNDER_CACHE.setdefault(o_fn, {})[dim] = _const_bound
        return _const_bound

    eqns = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pjit":
            raise ValueError("Trace un-jitted o_fn directly into make_crown_bounder.")
        eqns.append(eqn)

    const_set = set(jaxpr.constvars)

    @jax.jit
    def crown_bound(
        l_box: jax.Array, u_box: jax.Array, sign: float = 1.0
    ) -> tuple[jax.Array, jax.Array]:
        env_l: dict[Any, jax.Array] = {}
        env_u: dict[Any, jax.Array] = {}
        const_vals: dict[Any, jax.Array] = {}
        for cv, cval in zip(jaxpr.constvars, consts):
            arr = jnp.asarray(cval, dtype=jnp.float64)
            env_l[cv], env_u[cv] = arr, arr
            const_vals[cv] = arr
        env_l[jaxpr.invars[0]] = l_box
        env_u[jaxpr.invars[0]] = u_box

        for eqn in eqns:
            lo, hi = _forward_ibp_eqn(eqn, env_l, env_u)
            env_l[eqn.outvars[0]], env_u[eqn.outvars[0]] = lo, hi

        # Track which variables are constant (depend only on literals/constvars)
        is_const: dict[Any, bool] = {cv: True for cv in jaxpr.constvars}
        is_const[jaxpr.invars[0]] = False
        for eqn in eqns:
            is_const[eqn.outvars[0]] = all(
                _is_literal(v) or is_const.get(v, False) for v in eqn.invars
            )

        def is_const_var(v: Any) -> bool:
            return _is_literal(v) or is_const.get(v, False)

        def get_const_val(v: Any) -> jax.Array:
            if _is_literal(v):
                return jnp.asarray(v.val, dtype=jnp.float64)
            return env_l[v]

        lam: dict[Any, jax.Array] = {jaxpr.outvars[0]: jnp.asarray(sign, dtype=jnp.float64)}
        c_acc = jnp.asarray(0.0, dtype=jnp.float64)

        # Detect single-consumer log1p(exp(z)) -> fused convex softplus(z)
        consumer_count: dict[Any, int] = {}
        producer_eqn: dict[Any, Any] = {}
        for eqn in eqns:
            producer_eqn[eqn.outvars[0]] = eqn
            for v in eqn.invars:
                if not _is_literal(v):
                    consumer_count[v] = consumer_count.get(v, 0) + 1
        skip_vars: set[Any] = set()

        def add_lam(var: Any, delta: jax.Array) -> None:
            if is_const_var(var):
                return
            lam[var] = delta if var not in lam else (lam[var] + delta)

        for eqn in reversed(eqns):
            out_v = eqn.outvars[0]
            if out_v in skip_vars or out_v not in lam:
                continue
            lam_out = lam.pop(out_v)
            prim = eqn.primitive.name
            params = eqn.params

            if is_const_var(out_v):
                c_acc = c_acc + jnp.sum(lam_out * get_const_val(out_v))
                continue

            var_indices = [idx for idx, v in enumerate(eqn.invars) if not is_const_var(v)]
            is_affine = (
                (prim in LINEAR_PRIMS)
                or (prim in {"mul", "dot_general"} and len(var_indices) <= 1)
                or (prim == "div" and len(var_indices) == 1 and var_indices[0] == 0)
            )

            if is_affine:
                # Exact VJP at zero: f(z_var) = W z_var + b
                def _affine_fn(*var_args, _eqn=eqn, _var_idx=var_indices):
                    full_args = []
                    va_it = iter(var_args)
                    for idx, v in enumerate(_eqn.invars):
                        if idx in _var_idx:
                            full_args.append(next(va_it))
                        else:
                            full_args.append(get_const_val(v))
                    return _eqn.primitive.bind(*full_args, **_eqn.params)

                zeros_var = tuple(jnp.zeros_like(env_l[eqn.invars[idx]]) for idx in var_indices)
                b_val, vjp_fn = jax.vjp(_affine_fn, *zeros_var)
                grads = vjp_fn(lam_out)
                c_acc = c_acc + jnp.sum(lam_out * b_val)
                for idx, g_in in zip(var_indices, grads):
                    add_lam(eqn.invars[idx], g_in)
                continue

            # Bilinear multiplication: z1 * z2 (handle numpy/JAX broadcasting)
            if prim == "mul" and len(var_indices) == 2:
                v1, v2 = eqn.invars[0], eqn.invars[1]
                l1, u1 = env_l[v1], env_u[v1]
                l2, u2 = env_l[v2], env_u[v2]
                m1, r1 = 0.5 * (l1 + u1), 0.5 * (u1 - l1)
                m2, r2 = 0.5 * (l2 + u2), 0.5 * (u2 - l2)

                def _unbroadcast(arr: jax.Array, target_shape: tuple[int, ...]) -> jax.Array:
                    while arr.ndim > len(target_shape):
                        arr = jnp.sum(arr, axis=0)
                    reduce_axes = tuple(
                        ax for ax, (s_cur, s_tgt) in enumerate(zip(arr.shape, target_shape))
                        if s_tgt == 1 and s_cur != 1
                    )
                    if reduce_axes:
                        arr = jnp.sum(arr, axis=reduce_axes, keepdims=True)
                    return arr

                add_lam(v1, _unbroadcast(lam_out * m2, l1.shape))
                add_lam(v2, _unbroadcast(lam_out * m1, l2.shape))
                c_term = jnp.sum(-lam_out * (m1 * m2) + jnp.abs(lam_out) * (r1 * r2))
                c_acc = c_acc + c_term + SOUND_EPS * (1.0 + jnp.abs(c_term))
                continue

            # Bilinear dot_general(z1, z2): both operands depend on x
            if prim == "dot_general" and len(var_indices) == 2:
                v1, v2 = eqn.invars[0], eqn.invars[1]
                l1, u1 = env_l[v1], env_u[v1]
                l2, u2 = env_l[v2], env_u[v2]
                m1, r1 = 0.5 * (l1 + u1), 0.5 * (u1 - l1)
                m2, r2 = 0.5 * (l2 + u2), 0.5 * (u2 - l2)

                _, vjp_1 = jax.vjp(lambda z: eqn.primitive.bind(z, m2, **params), jnp.zeros_like(m1))
                _, vjp_2 = jax.vjp(lambda z: eqn.primitive.bind(m1, z, **params), jnp.zeros_like(m2))
                add_lam(v1, vjp_1(lam_out)[0])
                add_lam(v2, vjp_2(lam_out)[0])

                mm = eqn.primitive.bind(m1, m2, **params)
                rr = eqn.primitive.bind(r1, r2, **params)
                c_term = jnp.sum(-lam_out * mm + jnp.abs(lam_out) * rr)
                c_acc = c_acc + c_term + SOUND_EPS * (1.0 + jnp.abs(c_term))
                continue

            # Unary nonlinear primitives
            in_v = eqn.invars[var_indices[0]]
            l_in, u_in = env_l[in_v], env_u[in_v]

            if prim == "exp":
                lb_a, lb_b, ub_a, ub_b = _relax_convex(jnp.exp, jnp.exp, l_in, u_in)
            elif prim == "integer_pow" and params["y"] == 2:
                lb_a, lb_b, ub_a, ub_b = _relax_convex(lambda x: x**2, lambda x: 2.0 * x, l_in, u_in)
            elif prim == "log":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(jnp.log, lambda x: 1.0 / x, l_in, u_in)
            elif prim == "log1p":
                # Fused softplus pattern: log1p(exp(z)) is strictly convex with derivative sigmoid(z)
                prod = producer_eqn.get(in_v)
                if prod is not None and prod.primitive.name == "exp" and consumer_count.get(in_v, 0) == 1:
                    z_v = prod.invars[0]
                    if not is_const_var(z_v):
                        skip_vars.add(in_v)
                        lz, uz = env_l[z_v], env_u[z_v]
                        lb_a, lb_b, ub_a, ub_b = _relax_convex(
                            lambda x: jnp.logaddexp(0.0, x), jax.nn.sigmoid, lz, uz
                        )
                        lam_pos = jnp.maximum(lam_out, 0.0)
                        lam_neg = jnp.minimum(lam_out, 0.0)
                        add_lam(z_v, lam_pos * ub_a + lam_neg * lb_a)
                        c_acc = c_acc + jnp.sum(lam_pos * ub_b + lam_neg * lb_b)
                        continue
                lb_a, lb_b, ub_a, ub_b = _relax_concave(jnp.log1p, lambda x: 1.0 / (1.0 + x), l_in, u_in)
            elif prim == "sqrt":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(jnp.sqrt, lambda x: 0.5 / jnp.sqrt(x), l_in, u_in)
            elif prim == "tanh":
                lb_a, lb_b, ub_a, ub_b = _relax_tanh(l_in, u_in)
            elif prim == "max" and len(var_indices) == 1:
                other_idx = 1 - var_indices[0]
                c_val = get_const_val(eqn.invars[other_idx])
                # max(z, c) = c + relu(z - c)
                lb_a, lb_b_s, ub_a, ub_b_s = _relax_relu(l_in - c_val, u_in - c_val)
                lb_b = c_val + lb_b_s - lb_a * c_val
                ub_b = c_val + ub_b_s - ub_a * c_val
            else:
                raise NotImplementedError(f"CROWN primitive not supported: {prim}")

            lam_pos = jnp.maximum(lam_out, 0.0)
            lam_neg = jnp.minimum(lam_out, 0.0)
            add_lam(in_v, lam_pos * ub_a + lam_neg * lb_a)
            c_acc = c_acc + jnp.sum(lam_pos * ub_b + lam_neg * lb_b)

        a_out = lam.get(jaxpr.invars[0], jnp.zeros((dim,), dtype=jnp.float64))
        c_out = c_acc + SOUND_EPS * (1.0 + jnp.abs(c_acc))
        return a_out, c_out

    _BOUNDER_CACHE.setdefault(o_fn, {})[dim] = crown_bound
    return crown_bound


# =============================================================================
# 3. Closed-Form Piecewise-Tilted Gaussian Integration & Exact Sampling
# =============================================================================


def _log1mexp(x: jax.Array) -> jax.Array:
    """Stable log(1 - exp(x)) for x < 0."""
    x_safe = jnp.minimum(x, -1e-16)
    return jnp.where(
        x_safe < -0.6931471805599453,
        jnp.log1p(-jnp.exp(x_safe)),
        jnp.log(-jnp.expm1(x_safe)),
    )


def _log_std_normal_interval_mass(tl: jax.Array, tu: jax.Array) -> jax.Array:
    """Cancellation-free log(Phi(tu) - Phi(tl)) across three branches."""
    both_neg = tu <= 0.0
    both_pos = tl >= 0.0

    lnd_u = log_ndtr(jnp.minimum(tu, 0.0))
    lnd_l = log_ndtr(jnp.minimum(tl, -1e-16))
    b_neg = lnd_u + _log1mexp(lnd_l - lnd_u)

    lnd_nl = log_ndtr(-jnp.maximum(tl, 0.0))
    lnd_nu = log_ndtr(-jnp.maximum(tu, 1e-16))
    b_pos = lnd_nl + _log1mexp(lnd_nu - lnd_nl)

    mass_mid = 0.5 * (erf(tu / jnp.sqrt(2.0)) + erf(-tl / jnp.sqrt(2.0)))
    b_mid = jnp.log(jnp.maximum(mass_mid, 1e-300))

    return jnp.where(both_neg, b_neg, jnp.where(both_pos, b_pos, b_mid))


@jax.jit
def _log_gauss_box_integral(
    l: jax.Array,
    u: jax.Array,
    a: jax.Array,
    c: jax.Array,
    mu: jax.Array,
    sigma: jax.Array,
) -> jax.Array:
    """Closed-form log integral of exp(i(x) + a^T x + c) over box [l, u]."""
    mu_tilde = mu + (sigma**2) * a
    tl = (l - mu_tilde) / sigma
    tu = (u - mu_tilde) / sigma
    quad_shift = jnp.sum(mu * a + 0.5 * (sigma**2) * (a**2))
    return c + quad_shift + jnp.sum(_log_std_normal_interval_mass(tl, tu))


def _sample_trunc_std_normal_1d(rng: np.random.Generator, tl: float, tu: float) -> float:
    """Exact 1D draw from N(0, 1) truncated to [tl, tu]."""
    if min(abs(tl), abs(tu)) <= 5.0:
        pl = float(sp_ndtr(tl))
        pu = float(sp_ndtr(tu))
        if pu - pl > 1e-12:
            u = rng.uniform(pl, pu)
            u = min(max(u, 1e-16), 1.0 - 1e-16)
            return float(np.clip(sp_ndtri(u), tl, tu))

    # Tail regime: Robert's exact truncated exponential rejection
    flip = tu < 0.0
    a, b = (-tu, -tl) if flip else (tl, tu)
    lam = 0.5 * (a + np.sqrt(a * a + 4.0))
    width = b - a
    while True:
        u1 = rng.uniform(0.0, 1.0)
        if np.isfinite(width) and width < 50.0:
            z = a - np.log1p(-u1 * (-np.expm1(-lam * width))) / lam
        else:
            z = a - np.log(max(1.0 - u1, 1e-300)) / lam
        rho = np.exp(-0.5 * (z - lam) ** 2)
        if rng.uniform(0.0, 1.0) <= rho:
            return float(-z if flip else z)


def _sample_tilted_gauss_box(
    rng: np.random.Generator,
    lo: np.ndarray,
    hi: np.ndarray,
    a: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Exact O(d) draw from N(mu + sigma^2 * a, diag(sigma^2)) truncated to [lo, hi]."""
    mu_tilde = mu + (sigma**2) * a
    tl = (lo - mu_tilde) / sigma
    tu = (hi - mu_tilde) / sigma
    # Vectorized fast path when all coordinates are in the central regime
    if np.all(np.minimum(np.abs(tl), np.abs(tu)) <= 5.0):
        pl = sp_ndtr(tl)
        pu = sp_ndtr(tu)
        if np.all(pu - pl > 1e-12):
            u = rng.uniform(pl, pu)
            u = np.clip(u, 1e-16, 1.0 - 1e-16)
            z = np.clip(sp_ndtri(u), tl, tu)
            return mu_tilde + sigma * z
    return np.array(
        [mu_tilde[m] + sigma[m] * _sample_trunc_std_normal_1d(rng, float(tl[m]), float(tu[m])) for m in range(len(mu))],
        dtype=np.float64,
    )


def _sample_exterior_slab(
    rng: np.random.Generator,
    l0: np.ndarray,
    u0: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    slab_probs: np.ndarray,
) -> np.ndarray:
    """Exact O(d) rejection-free draw from exterior Omega_tail = union_j S_j."""
    d = len(mu)
    j = int(rng.choice(d, p=slab_probs))
    x = np.empty(d, dtype=np.float64)
    for m in range(j):
        tl = (l0[m] - mu[m]) / sigma[m]
        tu = (u0[m] - mu[m]) / sigma[m]
        x[m] = mu[m] + sigma[m] * _sample_trunc_std_normal_1d(rng, tl, tu)

    tl_j = (l0[j] - mu[j]) / sigma[j]
    tu_j = (u0[j] - mu[j]) / sigma[j]
    p_left = float(sp_ndtr(tl_j))
    p_right = float(sp_ndtr(-tu_j))
    if rng.uniform(0.0, p_left + p_right) < p_left:
        z = _sample_trunc_std_normal_1d(rng, -np.inf, tl_j)
    else:
        z = _sample_trunc_std_normal_1d(rng, tu_j, np.inf)
    x[j] = mu[j] + sigma[j] * z

    for m in range(j + 1, d):
        x[m] = mu[m] + sigma[m] * rng.standard_normal()
    return x


# =============================================================================
# 4. Piecewise-Tilted CROWN OS* Exact Sampler
# =============================================================================


def _best_box_bound(
    crown_bound_fn,
    lo: np.ndarray,
    hi: np.ndarray,
    mu_j: jax.Array,
    sigma_j: jax.Array,
    m_global: float,
    parent_a: np.ndarray | None = None,
    parent_c: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Monotonic volume shrinkage rule:
    Compare fresh CROWN linear bound vs parent inherited bound (if any) vs global ceiling,
    keeping whichever minimizes the closed-form tilted Gaussian integral U(B).
    """
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)
    a_cr_j, c_cr_j = crown_bound_fn(lo_j, hi_j, 1.0)
    lu_cr = float(_log_gauss_box_integral(lo_j, hi_j, a_cr_j, c_cr_j, mu_j, sigma_j))

    best_a = np.asarray(a_cr_j, dtype=np.float64)
    best_c = float(c_cr_j)
    best_lu = lu_cr

    # Compare against global constant ceiling (a=0, c=m_global)
    zero_a = jnp.zeros_like(mu_j)
    lu_glob = float(_log_gauss_box_integral(lo_j, hi_j, zero_a, jnp.asarray(m_global + SOUND_EPS), mu_j, sigma_j))
    if lu_glob < best_lu:
        best_a = np.zeros_like(lo)
        best_c = float(m_global + SOUND_EPS)
        best_lu = lu_glob

    # Compare against parent inherited bound restricted to child box
    if parent_a is not None and parent_c is not None:
        lu_par = float(
            _log_gauss_box_integral(
                lo_j, hi_j, jnp.asarray(parent_a), jnp.asarray(parent_c), mu_j, sigma_j
            )
        )
        if lu_par < best_lu:
            best_a = parent_a.copy()
            best_c = float(parent_c)
            best_lu = lu_par

    return best_a, best_c, best_lu


def sample_crown_os_star(
    counted_target,
    o_fn: Callable[[jax.Array], jax.Array],
    i_mu: np.ndarray,
    i_sigma: np.ndarray,
    m_global: float,
    n_draws: int = 64,
    seed: int = 0,
    max_splits: int = 64,
    target_accept_rate: float = 0.55,
) -> dict[str, Any]:
    """
    CROWN-Accelerated Piecewise-Tilted OS* Exact Sampler (Tier 0).
    Emits 100% i.i.d. exact draws on unbounded R^d with zero truncation bias.
    """
    dim = len(i_mu)
    mu = np.asarray(i_mu, dtype=np.float64)
    sigma = np.asarray(i_sigma, dtype=np.float64)
    mu_j = jnp.asarray(mu)
    sigma_j = jnp.asarray(sigma)

    crown_bound = make_crown_bounder(o_fn, dim)

    # Initial box Omega_0 = mu +- 3.0 sigma (exact exterior slabs cover full R^d tails)
    l0 = mu - 3.0 * sigma
    u0 = mu + 3.0 * sigma

    p_in = np.array(
        [float(sp_ndtr((u0[m] - mu[m]) / sigma[m]) - sp_ndtr((l0[m] - mu[m]) / sigma[m])) for m in range(dim)],
        dtype=np.float64,
    )
    slab_raw = np.array([(1.0 - p_in[j]) * np.prod(p_in[:j]) for j in range(dim)], dtype=np.float64)
    ext_base_mass = float(np.sum(slab_raw))
    slab_probs = slab_raw / max(ext_base_mass, 1e-300)
    log_u_tail = float(m_global + np.log(max(ext_base_mass, 1e-300)))

    a0, c0, lu0 = _best_box_bound(crown_bound, l0, u0, mu_j, sigma_j, m_global)

    l_list = [l0.copy()]
    u_list = [u0.copy()]
    a_list = [a0]
    c_list = [c0]
    log_u_list = [lu0]

    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    n_splits = 0
    n_proposals = 0
    envelope_violations = 0

    while len(draws) < n_draws:
        log_masses = np.array(log_u_list + [log_u_tail], dtype=np.float64)
        max_lm = float(np.max(log_masses))
        weights = np.exp(log_masses - max_lm)
        weights /= np.sum(weights)
        idx = int(rng.choice(len(weights), p=weights))
        n_proposals += 1

        if idx == len(l_list):
            x = _sample_exterior_slab(rng, l0, u0, mu, sigma, slab_probs)
            log_env = float(
                np.sum(-0.5 * ((x - mu) / sigma) ** 2 - 0.5 * np.log(2.0 * np.pi * (sigma**2)))
                + m_global
            )
            lp = float(counted_target.log_prob(jnp.asarray(x)))
            if lp > log_env + 1e-10:
                raise ValueError(f"Exterior envelope soundness violation: lp={lp:.6f} > log_env={log_env:.6f}")
            if np.log(rng.uniform(0.0, 1.0)) <= lp - log_env:
                draws.append(x)
            continue

        lo, hi = l_list[idx], u_list[idx]
        a_k, c_k = a_list[idx], c_list[idx]
        x = _sample_tilted_gauss_box(rng, lo, hi, a_k, mu, sigma)

        log_i = float(np.sum(-0.5 * ((x - mu) / sigma) ** 2 - 0.5 * np.log(2.0 * np.pi * (sigma**2))))
        log_env = log_i + float(np.dot(a_k, x)) + c_k

        # Only compute gradient if we might split on rejection
        may_split = (n_splits < max_splits) and (
            len(draws) < 8 or (float(len(draws)) / float(n_proposals) < target_accept_rate)
        )
        if may_split:
            lp_j, grad_lp_j = counted_target.value_and_grad(jnp.asarray(x))
            lp = float(lp_j)
        else:
            lp = float(counted_target.log_prob(jnp.asarray(x)))
            grad_lp_j = None

        if lp > log_env + 1e-10:
            raise ValueError(f"Box envelope soundness violation: lp={lp:.6f} > log_env={log_env:.6f}")

        if np.log(rng.uniform(0.0, 1.0)) <= lp - log_env:
            draws.append(x)
        elif may_split:
            # Gradient-gap split selection: j* = argmax_j |a_k[j] - d_j o(x)| * (hi[j] - lo[j])
            grad_i = -(x - mu) / (sigma**2)
            grad_o = np.asarray(grad_lp_j, dtype=np.float64) - grad_i
            gap_score = np.abs(a_k - grad_o) * (hi - lo)
            j_split = int(np.argmax(gap_score))

            # Split near tilted mean clamped to middle half of interval for balanced volume
            mu_t_j = mu[j_split] + (sigma[j_split] ** 2) * a_k[j_split]
            w_j = hi[j_split] - lo[j_split]
            split_pt = float(np.clip(mu_t_j, lo[j_split] + 0.25 * w_j, hi[j_split] - 0.25 * w_j))

            lo_l, hi_l = lo.copy(), hi.copy()
            hi_l[j_split] = split_pt
            lo_r, hi_r = lo.copy(), hi.copy()
            lo_r[j_split] = split_pt

            a_l, c_l, lu_l = _best_box_bound(crown_bound, lo_l, hi_l, mu_j, sigma_j, m_global, a_k, c_k)
            a_r, c_r, lu_r = _best_box_bound(crown_bound, lo_r, hi_r, mu_j, sigma_j, m_global, a_k, c_k)

            l_list[idx], u_list[idx], a_list[idx], c_list[idx], log_u_list[idx] = (
                lo_l,
                hi_l,
                a_l,
                c_l,
                lu_l,
            )
            l_list.append(lo_r)
            u_list.append(hi_r)
            a_list.append(a_r)
            c_list.append(c_r)
            log_u_list.append(lu_r)
            n_splits += 1

    log_all = np.array(log_u_list + [log_u_tail], dtype=np.float64)
    m_all = float(np.max(log_all))
    log_z_upper = float(m_all + np.log(np.sum(np.exp(log_all - m_all))))

    return {
        "draws": np.stack(draws, axis=0),
        "n_splits": n_splits,
        "n_proposals": n_proposals,
        "accept_rate": float(n_draws) / float(max(n_proposals, 1)),
        "log_z_upper": log_z_upper,
        "envelope_violations": envelope_violations,
        "boxes": {
            "l": np.stack(l_list, axis=0),
            "u": np.stack(u_list, axis=0),
            "a": np.stack(a_list, axis=0),
            "c": np.array(c_list, dtype=np.float64),
        },
    }
