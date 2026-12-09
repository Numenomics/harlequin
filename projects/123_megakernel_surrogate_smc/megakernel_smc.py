"""[MUTABLE] MegaKernel surrogate-compiled delayed-acceptance SMC (PoC).

Tempered SMC whose inner mutation kernel runs entirely on a *stage-frozen*
surrogate of the log target.  The exact oracle is touched exactly once per
particle per tempering rung (one batched evaluation), and the resulting
proposals are filtered by the exact Christen--Fox delayed-acceptance ratio

    alpha_DA(theta -> theta*) =
        min(1, exp(beta * [(l(theta*) - s(theta*)) - (l(theta) - s(theta))]))

where ``l`` is the exact log target and ``s`` the surrogate.

Why this is exact: the surrogate ``s`` is fitted from the *previous* rung's
particle cloud ``(theta_i, l_i, grad l_i)`` and is therefore independent of
the current rung's mutation RNG.  The inner kernel is a composition of exact
MH kernels on the surrogate bridge
``pi_tilde_beta(theta) ∝ p_0(theta)^(1-beta) exp(beta s(theta))``, so it is
exactly ``pi_tilde_beta``-invariant, where``pi_tilde_beta(theta) ∝
p_0(theta) exp(beta s(theta))``.  The delayed-acceptance filter then makes
the composite kernel exactly ``pi_beta``-invariant (T2 asymptotically exact;
T0 unbiased Z on a frozen ladder).

Simplifications relative to the full proposal (see README.md "Scope of this
PoC"):
  * ChEES-HMC inner kernel  ->  HMC with a fixed leapfrog count.
  * Fused device kernel     ->  JAX-jitted per-rung kernels (no Vulkan).
  * Waste-free sub-chains   ->  Rao-Blackwellized recycling of rejected exact
    evaluations, plus reuse of retained inner states for the whitening scale.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # ensures jax_enable_x64=True

_LOG2PI = float(np.log(2.0 * np.pi))
_N_LEAPFROG = 3
_TPOE_NU = 4.0


# ===========================================================================
# Stage-frozen surrogate families
# ===========================================================================


@dataclass(frozen=True)
class Surrogate:
    """A frozen surrogate of the log target, fitted in whitened coordinates.

    ``kind == "quadratic"``:  s(theta) = c + b.u + 0.5 u^T A u
    ``kind == "tpoe"``:       s(theta) = c + sum_k a_k f_k(u) - 0.5 conf |u|^2
    with ``u = (theta - center) / scale`` and
    ``f_k(u) = -0.5 (nu + 1) log(1 + |u - mu_k|^2 / (nu r_k^2))``.
    """

    kind: str
    center: np.ndarray
    scale: np.ndarray
    c: float
    b: np.ndarray
    A: np.ndarray | None = None
    centers: np.ndarray | None = None
    radii: np.ndarray | None = None
    coefs: np.ndarray | None = None
    confining: float = 0.0

    def params(self) -> tuple:
        center = jnp.asarray(self.center)
        scale = jnp.asarray(self.scale)
        if self.kind == "quadratic":
            return (center, scale, jnp.asarray(self.c), jnp.asarray(self.b), jnp.asarray(self.A))
        return (
            center,
            scale,
            jnp.asarray(self.c),
            jnp.asarray(self.coefs),
            jnp.asarray(self.centers),
            jnp.asarray(self.radii),
            jnp.asarray(self.confining),
        )


# --- surrogate value / gradient, single point and batched ------------------


def _quad_value(params: tuple, theta: jax.Array) -> jax.Array:
    center, scale, c, b, A = params
    u = (theta - center) / scale
    return c + u @ b + 0.5 * (u @ (A @ u))


def _tpoe_value(params: tuple, theta: jax.Array) -> jax.Array:
    center, scale, c, coefs, centers, radii, conf = params
    u = (theta - center) / scale
    diff = u[None, :] - centers
    d2 = jnp.sum(diff**2, axis=-1)
    f = -0.5 * (_TPOE_NU + 1.0) * jnp.log1p(d2 / (_TPOE_NU * radii**2))
    return c + coefs @ f - 0.5 * conf * jnp.sum(u * u)


_QUAD_VG_ONE = jax.jit(jax.value_and_grad(_quad_value, argnums=1))
_TPOE_VG_ONE = jax.jit(jax.value_and_grad(_tpoe_value, argnums=1))
_QUAD_V_ONE = jax.jit(_quad_value)
_TPOE_V_ONE = jax.jit(_tpoe_value)
_QUAD_VG_BATCH = jax.jit(jax.vmap(_QUAD_VG_ONE, in_axes=(None, 0)))
_TPOE_VG_BATCH = jax.jit(jax.vmap(_TPOE_VG_ONE, in_axes=(None, 0)))
_QUAD_V_BATCH = jax.jit(jax.vmap(_QUAD_V_ONE, in_axes=(None, 0)))
_TPOE_V_BATCH = jax.jit(jax.vmap(_TPOE_V_ONE, in_axes=(None, 0)))
_TPOE_HESS = jax.jit(jax.hessian(_tpoe_value, argnums=1))


def _sur_vg_one(sur: Surrogate):
    return _QUAD_VG_ONE if sur.kind == "quadratic" else _TPOE_VG_ONE


def _sur_vg_batch(sur: Surrogate):
    return _QUAD_VG_BATCH if sur.kind == "quadratic" else _TPOE_VG_BATCH


def _sur_v_one(sur: Surrogate):
    return _QUAD_V_ONE if sur.kind == "quadratic" else _TPOE_V_ONE


def _sur_v_batch(sur: Surrogate):
    return _QUAD_V_BATCH if sur.kind == "quadratic" else _TPOE_V_BATCH


# ===========================================================================
# Weighted ridge / score-matching fits (single batched linear solve)
# ===========================================================================


def _whiten(theta: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = (w[:, None] * theta).sum(0) / w.sum()
    var = (w[:, None] * (theta - m) ** 2).sum(0) / w.sum()
    return m, np.sqrt(np.maximum(var, 1e-8))


def _ridge_solve(X: np.ndarray, y: np.ndarray, sw: np.ndarray, ridge: float, n_free: int) -> np.ndarray:
    """Weighted ridge least squares with an unpenalized intercept (column 0)."""
    Xw = X * sw[:, None]
    yw = y * sw
    AtA = Xw.T @ Xw
    Atb = Xw.T @ yw
    reg = ridge * np.trace(AtA) / max(n_free, 1) * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    try:
        return np.linalg.solve(AtA + reg, Atb)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(AtA + reg, Atb, rcond=None)[0]


def _clip_hessian(A: np.ndarray, floor: float = 0.5) -> np.ndarray:
    """Project A onto the negative-definite cone so the surrogate is proper."""
    A = 0.5 * (A + A.T)
    evals, evecs = np.linalg.eigh(A)
    evals = np.minimum(evals, -floor)
    return (evecs * evals) @ evecs.T


def fit_quadratic_surrogate(
    theta: np.ndarray,
    values: np.ndarray,
    grads: np.ndarray,
    weights: np.ndarray,
    ridge: float = 1e-6,
    grad_weight: float = 1.0,
) -> Surrogate:
    """Weighted value + score matching fit of a local quadratic surrogate."""
    theta = np.asarray(theta, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    grads = np.asarray(grads, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    n, d = theta.shape
    m, s = _whiten(theta, w)
    u = (theta - m) / s
    v_mean = float(np.sum(w * values))
    yv = values - v_mean

    n_par = 1 + d + d * d
    Xv = np.zeros((n, n_par))
    Xv[:, 0] = 1.0
    Xv[:, 1 : 1 + d] = u
    for j in range(d):
        for k in range(d):
            Xv[:, 1 + d + j * d + k] = 0.5 * u[:, j] * u[:, k]

    Xg = np.zeros((n, d, n_par))
    for j in range(d):
        Xg[:, j, 1 + j] = 1.0
        for k in range(d):
            Xg[:, j, 1 + d + j * d + k] = u[:, k]
    yg = grads * s[None, :]

    sw = np.sqrt(w)
    X = np.concatenate([Xv, grad_weight * Xg.reshape(-1, n_par)], axis=0)
    y = np.concatenate([yv, grad_weight * yg.reshape(-1)], axis=0)
    ww = np.concatenate([sw, np.repeat(sw, d)])

    beta = _ridge_solve(X, y, ww, ridge, n_free=n_par - 1)
    c = float(beta[0] + v_mean)
    b = beta[1 : 1 + d]
    A = _clip_hessian(beta[1 + d :].reshape(d, d))
    return Surrogate(kind="quadratic", center=m, scale=s, c=c, b=b, A=A)


def _farthest_point_centers(u: np.ndarray, w: np.ndarray, n_centers: int) -> np.ndarray:
    n = u.shape[0]
    n_centers = int(min(n_centers, n))
    first = int(np.argmax(w))
    chosen = [first]
    d2 = np.sum((u - u[first]) ** 2, axis=1)
    for _ in range(n_centers - 1):
        idx = int(np.argmax(d2 * w))
        chosen.append(idx)
        d2 = np.minimum(d2, np.sum((u - u[idx]) ** 2, axis=1))
    return u[np.asarray(chosen)]


def fit_tpoe_surrogate(
    theta: np.ndarray,
    values: np.ndarray,
    grads: np.ndarray,
    weights: np.ndarray,
    n_centers: int = 6,
    ridge: float = 1e-6,
    grad_weight: float = 1.0,
    confining: float = 1e-2,
) -> Surrogate:
    """Weighted value + score matching fit of a structured heavy-tailed t-PoE."""
    theta = np.asarray(theta, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    grads = np.asarray(grads, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    n, d = theta.shape
    m, s = _whiten(theta, w)
    u = (theta - m) / s
    centers = _farthest_point_centers(u, w, n_centers)
    n_c = centers.shape[0]

    # per-centre radius: weighted RMS distance of the particles it owns
    diff = u[:, None, :] - centers[None, :, :]
    d2 = np.sum(diff**2, axis=-1)
    owner = np.argmin(d2, axis=1)
    radii = np.empty(n_c)
    for k in range(n_c):
        mask = owner == k
        if mask.any():
            radii[k] = np.sqrt(np.sum(w[mask] * d2[mask, k]) / max(w[mask].sum(), 1e-12))
        else:
            radii[k] = 1.0
    radii = np.maximum(radii, 1e-2)

    denom = _TPOE_NU * radii**2
    f = -0.5 * (_TPOE_NU + 1.0) * np.log1p(d2 / denom[None, :])
    df = -0.5 * (_TPOE_NU + 1.0) * 2.0 * diff / (denom[None, :, None] + d2[..., None])

    quad = -0.5 * confining * np.sum(u * u, axis=1)
    dquad = -confining * u
    v_mean = float(np.sum(w * values))
    yv = values - v_mean - quad

    n_par = 1 + n_c
    Xv = np.zeros((n, n_par))
    Xv[:, 0] = 1.0
    Xv[:, 1:] = f
    Xg = np.zeros((n, d, n_par))
    Xg[:, :, 1:] = np.transpose(df, (0, 2, 1))
    yg = grads * s[None, :] - dquad

    sw = np.sqrt(w)
    X = np.concatenate([Xv, grad_weight * Xg.reshape(-1, n_par)], axis=0)
    y = np.concatenate([yv, grad_weight * yg.reshape(-1)], axis=0)
    ww = np.concatenate([sw, np.repeat(sw, d)])

    beta = _ridge_solve(X, y, ww, ridge, n_free=n_par - 1)
    c = float(beta[0] + v_mean)
    coefs = np.maximum(beta[1:], 0.0)  # positive experts keep the PoE well behaved
    return Surrogate(
        kind="tpoe",
        center=m,
        scale=s,
        c=c,
        b=np.zeros(d),
        centers=centers,
        radii=radii,
        coefs=coefs,
        confining=confining,
    )


def fit_surrogate(kind: str, theta, values, grads, weights, **kw) -> Surrogate:
    theta = np.asarray(theta, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    grads = np.asarray(grads, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if kind == "quadratic":
        kw.pop("n_centers", None)
        kw.pop("tpoe_centers", None)
        kw.pop("confining", None)
        return fit_quadratic_surrogate(theta, values, grads, weights, **kw)
    if kind == "tpoe":
        kw.pop("tpoe_centers", None)
        return fit_tpoe_surrogate(theta, values, grads, weights, **kw)
    raise ValueError(f"unknown surrogate kind {kind!r}")


# ===========================================================================
# Inner kernel: HMC on the surrogate bridge
# ===========================================================================


def _base_log_prob(theta: jax.Array, base_mean: jax.Array, base_sd: jax.Array) -> jax.Array:
    u = (theta - base_mean) / base_sd
    return -0.5 * jnp.sum(u * u) - jnp.sum(jnp.log(base_sd)) - 0.5 * theta.size * _LOG2PI


def _base_grad(theta: jax.Array, base_mean: jax.Array, base_sd: jax.Array) -> jax.Array:
    return -(theta - base_mean) / base_sd**2


def _make_bridge_vg(sur_vg_one):
    """Fixed-prior bridge: log p0 + beta * log s, matching the SMC weights exp(dbeta*ell)."""

    def bridge_vg(params: tuple, theta: jax.Array):
        sur_params, beta, base_mean, base_sd = params
        s_val, s_grad = sur_vg_one(sur_params, theta)
        val = _base_log_prob(theta, base_mean, base_sd) + beta * s_val
        grad = _base_grad(theta, base_mean, base_sd) + beta * s_grad
        return val, grad

    return bridge_vg


def _make_hmc_kernel(vg, n_leap: int = _N_LEAPFROG):
    def one(params: tuple, theta: jax.Array, key: jax.Array, eps: jax.Array):
        k1, k2 = jax.random.split(key)
        p0 = jax.random.normal(k1, theta.shape)
        val0, g0 = vg(params, theta)
        p = p0 + 0.5 * eps * g0
        th = theta
        for _ in range(n_leap):
            th = th + eps * p
            val, g = vg(params, th)
            p = p + eps * g
        p = p - 0.5 * eps * g
        h0 = -val0 + 0.5 * jnp.sum(p0 * p0)
        h1 = -val + 0.5 * jnp.sum(p * p)
        acc = jnp.log(jax.random.uniform(k2)) < (h0 - h1)
        return jnp.where(acc, th, theta), acc.astype(jnp.float64)

    return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, None)))


_HMC_QUAD = _make_hmc_kernel(_make_bridge_vg(_QUAD_VG_ONE))
_HMC_TPOE = _make_hmc_kernel(_make_bridge_vg(_TPOE_VG_ONE))


# ===========================================================================
# Bookkeeping helpers
# ===========================================================================


def _logsumexp(x: jax.Array) -> jax.Array:
    m = jnp.max(x)
    return m + jnp.log(jnp.sum(jnp.exp(x - m)))


def _resample(key: jax.Array, log_w: jax.Array, n: int) -> jax.Array:
    w = np.exp(np.asarray(log_w, dtype=np.float64) - float(_logsumexp(log_w)))
    w = w / w.sum()
    seed = int(jax.random.randint(key, (), 0, 2**31 - 1))
    rng = np.random.default_rng(seed)
    positions = (rng.random() + np.arange(n)) / n
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, positions)
    return jnp.asarray(np.minimum(idx, w.shape[0] - 1))


def _next_beta(beta_prev: float, lp: jax.Array, log_w: jax.Array, ess_target: float, n: int) -> float:
    """Bisection on the next temperature so that the reweighted ESS hits the target."""
    lw = np.asarray(log_w, dtype=np.float64)
    lpn = np.asarray(lp, dtype=np.float64)

    def ess(delta: float) -> float:
        z = lw + delta * lpn
        z = z - z.max()
        ww = np.exp(z)
        return float(ww.sum() ** 2 / np.sum(ww * ww))

    if ess(1.0 - beta_prev) >= ess_target * n:
        return 1.0
    lo, hi = 0.0, 1.0 - beta_prev
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ess(mid) >= ess_target * n:
            lo = mid
        else:
            hi = mid
    return float(beta_prev + max(lo, 1e-4))


def _max_curvature(sur: Surrogate, theta_mean: jax.Array, particle_var: float) -> float:
    """Largest negative curvature of the surrogate near the cloud, in theta units.

    The empirical particle scale is folded in so that a broad surrogate fitted to
    a narrow cloud cannot produce a step size larger than the cloud itself.
    """
    if sur.kind == "quadratic":
        s = sur.scale
        hess = (sur.A / s[:, None]) / s[None, :]
        curv = float(max(-np.linalg.eigvalsh(hess).min(), 1e-3))
    else:
        params = sur.params()
        hess = _TPOE_HESS(params, theta_mean)
        curv = float(max(-np.linalg.eigvalsh(np.asarray(hess)).min(), 1e-3))
    return float(max(curv, 1.0 / max(particle_var, 1e-6)))


def _adapt_k(k_prev: int, r2: float, da_prev: float, k_min: int, k_max: int) -> int:
    """Oracle-free K adaptation (uses only the frozen surrogate fit and past acceptance)."""
    if r2 < 0.30:
        return k_min
    if r2 < 0.60:
        return max(k_min, min(k_prev, 2))
    if da_prev > 0.65:
        return min(k_prev + 1, k_max)
    if da_prev < 0.35:
        return max(k_prev - 1, k_min)
    return k_prev


# ===========================================================================
# MegaKernel surrogate-SMC
# ===========================================================================


@dataclass
class SMCResult:
    particles: np.ndarray
    log_weights: np.ndarray
    log_z: float
    betas: np.ndarray
    ess: np.ndarray
    da_accept: np.ndarray
    k_steps: np.ndarray
    step_size: np.ndarray
    surrogate_r2: np.ndarray
    inner_accept: np.ndarray
    n_exact: int
    wall_sec: float = 0.0
    extra: dict = field(default_factory=dict)


def tempered_smc(
    oracle,
    base_mean: np.ndarray,
    base_sd: np.ndarray,
    *,
    n_particles: int = 128,
    n_rungs: int | None = None,
    betas: np.ndarray | None = None,
    ess_target: float = 0.5,
    seed: int = 0,
    surrogate_kind: str = "quadratic",
    inner_steps: int = 8,
    k_min: int = 1,
    k_max: int = 16,
    adapt_k: bool = True,
    recycle: bool = True,
    tpoe_centers: int = 6,
    ridge: float = 1e-6,
    grad_weight: float = 1.0,
    max_rungs: int = 80,
) -> SMCResult:
    """Tempered SMC with a surrogate-compiled inner kernel and exact DA filter."""
    t_start = time.perf_counter()
    d = int(base_mean.shape[0])
    n = int(n_particles)
    base_mean = np.asarray(base_mean, dtype=np.float64)
    base_sd = np.asarray(base_sd, dtype=np.float64)
    base_mean_j = jnp.asarray(base_mean)
    base_sd_j = jnp.asarray(base_sd)

    vg_fn = jax.jit(jax.vmap(oracle.value_and_grad))
    exact0 = int(getattr(oracle, "total_calls", 0))

    key = jax.random.PRNGKey(seed)
    key, sub = jax.random.split(key)
    theta = base_mean_j + base_sd_j * jax.random.normal(sub, (n, d), dtype=jnp.float64)
    lp, grad = vg_fn(theta)

    log_w = jnp.zeros(n)
    log_z = 0.0
    lse_prev = float(jnp.log(n))
    beta_prev = 0.0

    rec = {k: [] for k in ("betas", "ess", "da", "k", "eps", "r2", "inner", "alpha", "psd", "psdprop", "nan")}
    k_steps = int(inner_steps)
    eps = 0.3
    da_prev = 0.5

    betas_seq = list(np.asarray(betas, dtype=np.float64)) if betas is not None else None
    if betas_seq is not None:
        assert betas_seq[0] == 0.0
        max_rungs = len(betas_seq) - 1

    hmc = _HMC_QUAD if surrogate_kind == "quadratic" else _HMC_TPOE
    t = 0
    while t < max_rungs:
        if betas_seq is not None:
            if t + 1 >= len(betas_seq):
                break
            beta = float(betas_seq[t + 1])
        else:
            beta = _next_beta(beta_prev, lp, log_w, ess_target, n)
            if n_rungs is not None and t >= n_rungs - 1:
                beta = 1.0

        # --- importance reweighting -------------------------------------
        log_w = log_w + (beta - beta_prev) * lp
        lse_new = float(_logsumexp(log_w))
        log_z += lse_new - lse_prev
        log_w = log_w - lse_new
        lse_prev = 0.0  # log_w is normalized from here on
        w = np.exp(np.asarray(log_w, dtype=np.float64))
        ess = float(1.0 / np.sum(w * w))

        if ess < ess_target * n:
            key, sub = jax.random.split(key)
            idx = _resample(sub, log_w, n)
            theta, lp, grad = theta[idx], lp[idx], grad[idx]
            log_w = jnp.zeros(n)
            lse_prev = float(jnp.log(n))
            w = np.full(n, 1.0 / n)
        else:
            w = w / w.sum()

        # --- stage-frozen surrogate from the previous cloud -------------
        sur = fit_surrogate(
            surrogate_kind,
            theta,
            lp,
            grad,
            w,
            tpoe_centers=tpoe_centers,
            n_centers=tpoe_centers,
            ridge=ridge,
            grad_weight=grad_weight,
        )
        sur_params = sur.params()
        sur_v = _sur_v_batch(sur)
        s_cur = sur_v(sur_params, theta)
        g_hat = _sur_vg_batch(sur)(sur_params, theta)[1]
        g_np = np.asarray(grad)
        w_mean = np.sum(w[:, None] * g_np, axis=0)
        sst = float(np.sum(w * np.sum((g_np - w_mean) ** 2, axis=1)))
        sse = float(np.sum(w * np.sum((g_np - np.asarray(g_hat)) ** 2, axis=1)))
        r2 = float(1.0 - sse / max(sst, 1e-12))

        # --- oracle-free K and step-size choice --------------------------
        if adapt_k:
            k_steps = _adapt_k(k_steps, r2, da_prev, k_min, k_max)
        theta_np = np.asarray(theta)
        w_mean_theta = np.sum(w[:, None] * theta_np, axis=0)
        particle_var = float(np.mean(np.sum(w[:, None] * (theta_np - w_mean_theta) ** 2, axis=1)))
        max_curv = _max_curvature(sur, jnp.asarray(w_mean_theta), particle_var)
        eps = float(np.clip(0.30 / np.sqrt(max_curv), 1e-3, 0.5))

        # --- fused inner surrogate kernel --------------------------------
        theta_cur, lp_cur, grad_cur = theta, lp, grad
        bridge_params = (sur_params, jnp.asarray(beta), base_mean_j, base_sd_j)
        theta_star = theta_cur
        inner_acc = jnp.array([1.0])
        for _ in range(k_steps):
            key, sub = jax.random.split(key)
            theta_star, inner_acc = hmc(
                bridge_params, theta_star, jax.random.split(sub, n), jnp.asarray(eps)
            )
        inner_acc_rate = float(jnp.mean(inner_acc))
        _ts = np.asarray(theta_star)
        _psd_prop = float(np.sqrt(np.mean(np.sum((_ts - _ts.mean(0)) ** 2, axis=1))))

        # --- one batched exact oracle evaluation + DA filter -------------
        lp_star, grad_star = vg_fn(theta_star)
        s_star = sur_v(sur_params, theta_star)
        log_alpha = beta * ((lp_star - s_star) - (lp_cur - s_cur))
        alpha = np.clip(np.exp(np.minimum(0.0, np.asarray(log_alpha))), 0.0, 1.0)
        key, sub = jax.random.split(key)
        accept = np.log(np.asarray(jax.random.uniform(sub, (n,)))) < np.asarray(log_alpha)
        da_rate = float(np.mean(accept))

        if recycle:
            a_safe = np.clip(alpha, 0.0, 1.0 - 1e-12)
            log_w_aug = jnp.concatenate(
                [
                    log_w + jnp.log1p(-jnp.asarray(a_safe)),
                    log_w + jnp.log(jnp.asarray(a_safe) + 1e-300),
                ]
            )
            key, sub = jax.random.split(key)
            idx = _resample(sub, log_w_aug, n)
            theta_all = jnp.concatenate([theta_cur, theta_star])
            lp_all = jnp.concatenate([lp_cur, lp_star])
            grad_all = jnp.concatenate([grad_cur, grad_star])
            theta, lp, grad = theta_all[idx], lp_all[idx], grad_all[idx]
            log_w = jnp.zeros(n)
            lse_prev = float(jnp.log(n))
        else:
            acc_mask = jnp.asarray(accept)
            theta = jnp.where(acc_mask[:, None], theta_star, theta_cur)
            lp = jnp.where(acc_mask, lp_star, lp_cur)
            grad = jnp.where(acc_mask[:, None], grad_star, grad_cur)

        rec["betas"].append(beta)
        rec["ess"].append(ess)
        rec["da"].append(da_rate)
        rec["k"].append(k_steps)
        rec["eps"].append(eps)
        rec["r2"].append(r2)
        rec["inner"].append(inner_acc_rate)
        rec["alpha"].append(float(np.mean(alpha)))
        rec["nan"].append(int(np.sum(~np.isfinite(log_alpha))))
        rec["psdprop"].append(_psd_prop)
        _th = np.asarray(theta)
        _w = np.exp(np.asarray(log_w) - float(_logsumexp(log_w)))
        _mu = np.sum(_w[:, None] * _th, axis=0)
        rec["psd"].append(float(np.sqrt(np.sum(_w[:, None] * np.sum((_th - _mu) ** 2, axis=1)))))
        beta_prev = beta
        da_prev = da_rate
        t += 1
        if beta >= 1.0 - 1e-12:
            break

    w = np.asarray(log_w, dtype=np.float64)
    log_weights = w - float(np.logaddexp.reduce(w)) if w.size else w
    return SMCResult(
        particles=np.asarray(theta, dtype=np.float64),
        log_weights=log_weights,
        log_z=float(log_z),
        betas=np.asarray(rec["betas"], dtype=np.float64),
        ess=np.asarray(rec["ess"], dtype=np.float64),
        da_accept=np.asarray(rec["da"], dtype=np.float64),
        k_steps=np.asarray(rec["k"], dtype=np.int64),
        step_size=np.asarray(rec["eps"], dtype=np.float64),
        surrogate_r2=np.asarray(rec["r2"], dtype=np.float64),
        inner_accept=np.asarray(rec["inner"], dtype=np.float64),
        n_exact=int(getattr(oracle, "total_calls", 0)) - exact0,
        wall_sec=time.perf_counter() - t_start,
        extra={
            "alpha": np.asarray(rec["alpha"]),
            "particle_sd": np.asarray(rec["psd"]),
            "proposal_sd": np.asarray(rec["psdprop"]),
            "n_nonfinite_alpha": np.asarray(rec["nan"]),
        },
    )


# ===========================================================================
# Baselines
# ===========================================================================


def exact_tempered_smc(
    oracle,
    base_mean: np.ndarray,
    base_sd: np.ndarray,
    *,
    n_particles: int = 128,
    betas: np.ndarray | None = None,
    ess_target: float = 0.5,
    seed: int = 0,
    n_mutation: int = 4,
    max_rungs: int = 80,
) -> SMCResult:
    """Standard tempered SMC with exact preconditioned-MALA mutation."""
    t_start = time.perf_counter()
    d = int(base_mean.shape[0])
    n = int(n_particles)
    base_mean = np.asarray(base_mean, dtype=np.float64)
    base_sd = np.asarray(base_sd, dtype=np.float64)
    base_mean_j = jnp.asarray(base_mean)
    base_sd_j = jnp.asarray(base_sd)
    vg_fn = jax.jit(jax.vmap(oracle.value_and_grad))
    exact0 = int(getattr(oracle, "total_calls", 0))

    key = jax.random.PRNGKey(seed)
    key, sub = jax.random.split(key)
    theta = base_mean_j + base_sd_j * jax.random.normal(sub, (n, d), dtype=jnp.float64)
    lp, grad = vg_fn(theta)

    log_w = jnp.zeros(n)
    log_z = 0.0
    lse_prev = float(jnp.log(n))
    beta_prev = 0.0
    eps = 0.3

    rec = {k: [] for k in ("betas", "ess", "acc", "eps")}
    betas_seq = list(np.asarray(betas, dtype=np.float64)) if betas is not None else None
    if betas_seq is not None:
        max_rungs = len(betas_seq) - 1

    t = 0
    while t < max_rungs:
        if betas_seq is not None:
            if t + 1 >= len(betas_seq):
                break
            beta = float(betas_seq[t + 1])
        else:
            beta = _next_beta(beta_prev, lp, log_w, ess_target, n)

        log_w = log_w + (beta - beta_prev) * lp
        lse_new = float(_logsumexp(log_w))
        log_z += lse_new - lse_prev
        log_w = log_w - lse_new
        lse_prev = 0.0  # log_w is normalized from here on
        w = np.exp(np.asarray(log_w, dtype=np.float64))
        ess = float(1.0 / np.sum(w * w))
        if ess < ess_target * n:
            key, sub = jax.random.split(key)
            idx = _resample(sub, log_w, n)
            theta, lp, grad = theta[idx], lp[idx], grad[idx]
            log_w = jnp.zeros(n)
            lse_prev = float(jnp.log(n))

        theta_np = np.asarray(theta)
        scale = np.maximum(np.std(theta_np, axis=0), 1e-4)
        prec = jnp.asarray(scale**2)
        sqrt_prec = jnp.sqrt(prec)
        lp_beta = _base_log_prob(theta, base_mean_j, base_sd_j) + beta * lp
        g_beta = _base_grad(theta, base_mean_j, base_sd_j) + beta * grad
        accs = []
        for _ in range(n_mutation):
            key, sub = jax.random.split(key)
            k1, k2 = jax.random.split(sub)
            mean_f = theta + 0.5 * eps**2 * prec * g_beta
            prop = mean_f + eps * sqrt_prec * jax.random.normal(k1, theta.shape, dtype=jnp.float64)
            lp_p, g_p = vg_fn(prop)
            lp_beta_p = _base_log_prob(prop, base_mean_j, base_sd_j) + beta * lp_p
            g_beta_p = _base_grad(prop, base_mean_j, base_sd_j) + beta * g_p
            mean_r = prop + 0.5 * eps**2 * prec * g_beta_p
            log_q_f = -0.5 * jnp.sum((prop - mean_f) ** 2 / prec, axis=1) / eps**2
            log_q_r = -0.5 * jnp.sum((theta - mean_r) ** 2 / prec, axis=1) / eps**2
            log_a = lp_beta_p - lp_beta + log_q_r - log_q_f
            acc = jnp.log(jax.random.uniform(k2, (n,), dtype=jnp.float64)) < log_a
            theta = jnp.where(acc[:, None], prop, theta)
            lp = jnp.where(acc, lp_p, lp)
            grad = jnp.where(acc[:, None], g_p, grad)
            lp_beta = jnp.where(acc, lp_beta_p, lp_beta)
            g_beta = jnp.where(acc[:, None], g_beta_p, g_beta)
            accs.append(float(jnp.mean(acc)))
        acc_rate = float(np.mean(accs))
        eps = float(np.clip(eps * np.exp(0.2 * (acc_rate - 0.55)), 1e-3, 2.0))

        rec["betas"].append(beta)
        rec["ess"].append(ess)
        rec["acc"].append(acc_rate)
        rec["eps"].append(eps)
        beta_prev = beta
        t += 1
        if beta >= 1.0 - 1e-12:
            break

    w = np.asarray(log_w, dtype=np.float64)
    log_weights = w - float(np.logaddexp.reduce(w)) if w.size else w
    return SMCResult(
        particles=np.asarray(theta, dtype=np.float64),
        log_weights=log_weights,
        log_z=float(log_z),
        betas=np.asarray(rec["betas"], dtype=np.float64),
        ess=np.asarray(rec["ess"], dtype=np.float64),
        da_accept=np.asarray(rec["acc"], dtype=np.float64),
        k_steps=np.full(len(rec["acc"]), n_mutation, dtype=np.int64),
        step_size=np.asarray(rec["eps"], dtype=np.float64),
        surrogate_r2=np.zeros(len(rec["acc"])),
        inner_accept=np.asarray(rec["acc"], dtype=np.float64),
        n_exact=int(getattr(oracle, "total_calls", 0)) - exact0,
        wall_sec=time.perf_counter() - t_start,
    )


def da_mcmc_reference(
    oracle,
    *,
    dim: int,
    n_steps: int = 320,
    burn: int = 120,
    inner_steps: int = 6,
    seed: int = 0,
    window: int = 20,
    min_cloud: int = 64,
    surrogate_kind: str = "quadratic",
) -> dict:
    """Single-chain delayed-acceptance MCMC (the #07 comparator, no SMC cloud reuse)."""
    t_start = time.perf_counter()
    vg_fn = jax.jit(jax.vmap(oracle.value_and_grad))
    exact0 = int(getattr(oracle, "total_calls", 0))
    key = jax.random.PRNGKey(seed)
    base_mean_j = jnp.zeros(dim)
    base_sd_j = jnp.ones(dim)
    theta = jnp.asarray(np.random.default_rng(seed).normal(0.0, 1.0, size=dim))

    def eval_one(x):
        v, g = vg_fn(x[None, :])
        return v[0], g[0]

    lp, grad = eval_one(theta)
    cloud_theta = [np.asarray(theta)]
    cloud_lp = [float(lp)]
    cloud_grad = [np.asarray(grad)]
    sur = None
    sur_params = None
    sur_v = None
    hmc = _HMC_QUAD if surrogate_kind == "quadratic" else _HMC_TPOE
    eps = 0.25
    draws = []
    accepts = 0

    for t in range(n_steps):
        if t >= burn and (t - burn) % window == 0 and len(cloud_theta) >= min_cloud:
            ct = np.asarray(cloud_theta[-600:])
            cl = np.asarray(cloud_lp[-600:])
            cg = np.asarray(cloud_grad[-600:])
            sur = fit_surrogate(surrogate_kind, ct, cl, cg, np.full(len(ct), 1.0 / len(ct)))
            sur_params = sur.params()
            sur_v = _sur_v_one(sur)
            max_curv = _max_curvature(
                sur, jnp.asarray(ct.mean(0)), float(np.mean(np.var(ct, axis=0)))
            )
            eps = float(np.clip(0.30 / np.sqrt(max_curv), 1e-3, 0.5))
        if sur is None:
            key, sub = jax.random.split(key)
            theta_p = theta + 0.05 * jax.random.normal(sub, (dim,), dtype=jnp.float64)
            lp_p, g_p = eval_one(theta_p)
            if np.log(np.asarray(jax.random.uniform(key))) < float(lp_p - lp):
                theta, lp, grad = theta_p, lp_p, g_p
        else:
            s_cur = sur_v(sur_params, theta)
            theta_p = theta
            for _ in range(inner_steps):
                key, sub = jax.random.split(key)
                theta_p, _ = hmc(
                    (sur_params, jnp.asarray(1.0), base_mean_j, base_sd_j),
                    theta_p[None, :],
                    jax.random.split(sub, 1),
                    jnp.asarray(eps),
                )
                theta_p = theta_p[0]
            lp_p, g_p = eval_one(theta_p)
            s_p = sur_v(sur_params, theta_p)
            log_a = (lp_p - s_p) - (lp - s_cur)
            key, sub = jax.random.split(key)
            if np.log(np.asarray(jax.random.uniform(sub))) < float(min(0.0, np.asarray(log_a))):
                theta, lp, grad = theta_p, lp_p, g_p
                accepts += 1
        cloud_theta.append(np.asarray(theta))
        cloud_lp.append(float(lp))
        cloud_grad.append(np.asarray(grad))
        if t >= burn:
            draws.append(np.asarray(theta))

    return {
        "draws": np.asarray(draws, dtype=np.float64),
        "accept_rate": accepts / max(n_steps - burn, 1),
        "n_exact": int(getattr(oracle, "total_calls", 0)) - exact0,
        "wall_sec": time.perf_counter() - t_start,
    }


__all__ = [
    "Surrogate",
    "SMCResult",
    "fit_surrogate",
    "fit_quadratic_surrogate",
    "fit_tpoe_surrogate",
    "tempered_smc",
    "exact_tempered_smc",
    "da_mcmc_reference",
]
