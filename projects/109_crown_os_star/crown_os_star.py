"""
projects/109_crown_os_star/crown_os_star.py
Baseline: Naive Interval-Arithmetic (IBP) flat-box OS* exact sampler (Tier 0).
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
    "crown_os_star.py requires jax_enable_x64=True for sound envelopes."
)

SOUND_EPS = 1e-12
_IBP_CACHE: weakref.WeakKeyDictionary[Any, dict[int, Callable]] = weakref.WeakKeyDictionary()


def _is_literal(v: Any) -> bool:
    return hasattr(v, "val")


def _forward_ibp_eqn(eqn, env_l: dict, env_u: dict) -> tuple[jax.Array, jax.Array]:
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


def _make_ibp_upper_bounder(o_fn: Callable[[jax.Array], jax.Array], dim: int):
    per_fn = _IBP_CACHE.get(o_fn)
    if per_fn is not None and dim in per_fn:
        return per_fn[dim]

    closed = jax.make_jaxpr(o_fn)(jnp.zeros((dim,), dtype=jnp.float64))
    jaxpr = closed.jaxpr
    consts = closed.consts

    @jax.jit
    def ibp_upper(l_box: jax.Array, u_box: jax.Array) -> jax.Array:
        if _is_literal(jaxpr.outvars[0]):
            c = jnp.asarray(jaxpr.outvars[0].val, dtype=jnp.float64)
            return c + SOUND_EPS * (1.0 + jnp.abs(c))
        env_l: dict[Any, jax.Array] = {}
        env_u: dict[Any, jax.Array] = {}
        for cv, cval in zip(jaxpr.constvars, consts):
            arr = jnp.asarray(cval, dtype=jnp.float64)
            env_l[cv], env_u[cv] = arr, arr
        env_l[jaxpr.invars[0]] = l_box
        env_u[jaxpr.invars[0]] = u_box
        for eqn in jaxpr.eqns:
            lo, hi = _forward_ibp_eqn(eqn, env_l, env_u)
            env_l[eqn.outvars[0]], env_u[eqn.outvars[0]] = lo, hi
        hi_out = env_u[jaxpr.outvars[0]]
        return hi_out + SOUND_EPS * (1.0 + jnp.abs(hi_out))

    _IBP_CACHE.setdefault(o_fn, {})[dim] = ibp_upper
    return ibp_upper


def _log1mexp(x: jax.Array) -> jax.Array:
    x_safe = jnp.minimum(x, -1e-16)
    return jnp.where(
        x_safe < -0.6931471805599453,
        jnp.log1p(-jnp.exp(x_safe)),
        jnp.log(-jnp.expm1(x_safe)),
    )


def _log_std_normal_interval_mass(tl: jax.Array, tu: jax.Array) -> jax.Array:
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
    c: jax.Array,
    mu: jax.Array,
    sigma: jax.Array,
) -> jax.Array:
    tl = (l - mu) / sigma
    tu = (u - mu) / sigma
    return c + jnp.sum(_log_std_normal_interval_mass(tl, tu))


def _sample_trunc_std_normal_1d(rng: np.random.Generator, tl: float, tu: float) -> float:
    if min(abs(tl), abs(tu)) <= 5.0:
        pl = float(sp_ndtr(tl))
        pu = float(sp_ndtr(tu))
        if pu - pl > 1e-12:
            u = rng.uniform(pl, pu)
            u = min(max(u, 1e-16), 1.0 - 1e-16)
            return float(np.clip(sp_ndtri(u), tl, tu))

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


def _sample_exterior_slab(
    rng: np.random.Generator,
    l0: np.ndarray,
    u0: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    slab_probs: np.ndarray,
) -> np.ndarray:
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


def sample_crown_os_star(
    counted_target,
    o_fn: Callable[[jax.Array], jax.Array],
    i_mu: np.ndarray,
    i_sigma: np.ndarray,
    m_global: float,
    n_draws: int = 64,
    seed: int = 0,
    max_splits: int = 96,
) -> dict[str, Any]:
    """Baseline: Naive IBP flat-box OS* exact rejection sampler."""
    dim = len(i_mu)
    mu = np.asarray(i_mu, dtype=np.float64)
    sigma = np.asarray(i_sigma, dtype=np.float64)
    mu_j = jnp.asarray(mu)
    sigma_j = jnp.asarray(sigma)

    ibp_upper = _make_ibp_upper_bounder(o_fn, dim)
    l0 = mu - 6.0 * sigma
    u0 = mu + 6.0 * sigma

    p_in = np.array(
        [float(sp_ndtr((u0[m] - mu[m]) / sigma[m]) - sp_ndtr((l0[m] - mu[m]) / sigma[m])) for m in range(dim)],
        dtype=np.float64,
    )
    slab_raw = np.array([(1.0 - p_in[j]) * np.prod(p_in[:j]) for j in range(dim)], dtype=np.float64)
    ext_base_mass = float(np.sum(slab_raw))
    slab_probs = slab_raw / max(ext_base_mass, 1e-300)
    log_u_tail = float(m_global + np.log(max(ext_base_mass, 1e-300)))

    c0 = float(min(float(ibp_upper(jnp.asarray(l0), jnp.asarray(u0))), m_global + SOUND_EPS))
    lu0 = float(_log_gauss_box_integral(jnp.asarray(l0), jnp.asarray(u0), jnp.asarray(c0), mu_j, sigma_j))

    l_list = [l0.copy()]
    u_list = [u0.copy()]
    a_list = [np.zeros(dim, dtype=np.float64)]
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
                envelope_violations += 1
            if np.log(rng.uniform(0.0, 1.0)) <= lp - log_env:
                draws.append(x)
            continue

        lo, hi = l_list[idx], u_list[idx]
        c_k = c_list[idx]
        tl = (lo - mu) / sigma
        tu = (hi - mu) / sigma
        pl, pu = sp_ndtr(tl), sp_ndtr(tu)
        if np.all(np.minimum(np.abs(tl), np.abs(tu)) <= 5.0) and np.all(pu - pl > 1e-12):
            u_draw = np.clip(rng.uniform(pl, pu), 1e-16, 1.0 - 1e-16)
            x = mu + sigma * np.clip(sp_ndtri(u_draw), tl, tu)
        else:
            x = np.array(
                [mu[m] + sigma[m] * _sample_trunc_std_normal_1d(rng, float(tl[m]), float(tu[m])) for m in range(dim)],
                dtype=np.float64,
            )

        log_i = float(np.sum(-0.5 * ((x - mu) / sigma) ** 2 - 0.5 * np.log(2.0 * np.pi * (sigma**2))))
        lp = float(counted_target.log_prob(jnp.asarray(x)))
        log_env = log_i + c_k
        if lp > log_env + 1e-10:
            envelope_violations += 1
        if np.log(rng.uniform(0.0, 1.0)) <= lp - log_env:
            draws.append(x)
        elif n_splits < max_splits:
            j_split = int(np.argmax(hi - lo))
            mid = 0.5 * (lo[j_split] + hi[j_split])
            lo_l, hi_l = lo.copy(), hi.copy()
            hi_l[j_split] = mid
            lo_r, hi_r = lo.copy(), hi.copy()
            lo_r[j_split] = mid

            c_l = float(min(float(ibp_upper(jnp.asarray(lo_l), jnp.asarray(hi_l))), c_k))
            c_r = float(min(float(ibp_upper(jnp.asarray(lo_r), jnp.asarray(hi_r))), c_k))
            lu_l = float(_log_gauss_box_integral(jnp.asarray(lo_l), jnp.asarray(hi_l), jnp.asarray(c_l), mu_j, sigma_j))
            lu_r = float(_log_gauss_box_integral(jnp.asarray(lo_r), jnp.asarray(hi_r), jnp.asarray(c_r), mu_j, sigma_j))

            l_list[idx], u_list[idx], c_list[idx], log_u_list[idx] = lo_l, hi_l, c_l, lu_l
            l_list.append(lo_r)
            u_list.append(hi_r)
            a_list.append(np.zeros(dim, dtype=np.float64))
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
