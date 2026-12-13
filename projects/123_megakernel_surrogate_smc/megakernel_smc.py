"""[MUTABLE] MegaKernel surrogate-compiled delayed-acceptance SMC (PoC).

Tempered SMC on a fixed ladder ``0 = beta_0 < ... < beta_T = 1`` for the path
``pi_beta(theta) ∝ p_0(theta) exp(beta l(theta))``.  The inner mutation kernel
runs entirely on a *stage-frozen* surrogate ``s`` of the log likelihood ``l``;
the exact oracle is touched once per particle per rung (one batched
evaluation), and the proposals are filtered by the exact Christen--Fox
delayed-acceptance ratio

    alpha_DA(theta -> theta*) =
        min(1, exp(beta * [(l(theta*) - s(theta*)) - (l(theta) - s(theta))])).

Why this is exact: ``s`` is fitted from the reweighted cloud *before* the rung's
mutation, so it does not depend on the mutation RNG.  The inner kernel is ``K``
repeats of one reversible HMC kernel on ``p_0 exp(beta s)``, hence reversible
with respect to it, and the DA filter then makes the composite kernel exactly
``pi_beta``-invariant.

Simplifications relative to the proposal (see README.md "Scope of this PoC"):
  * ChEES-HMC inner kernel  ->  HMC with a fixed leapfrog count.
  * Fused device kernel     ->  JAX-jitted per-rung kernels (no Vulkan).
  * Waste-free sub-chains   ->  Rao-Blackwellized recycling of the DA step.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def _quad_value(params: tuple, theta: jax.Array) -> jax.Array:
    center, scale, c, b, A = params
    u = (theta - center) / scale
    return c + u @ b + 0.5 * (u @ (A @ u))


def _tpoe_value(params: tuple, theta: jax.Array) -> jax.Array:
    center, scale, c, coefs, centers, radii, conf = params
    u = (theta - center) / scale
    d2 = jnp.sum((u[None, :] - centers) ** 2, axis=-1)
    f = -0.5 * (_TPOE_NU + 1.0) * jnp.log1p(d2 / (_TPOE_NU * radii**2))
    return c + coefs @ f - 0.5 * conf * jnp.sum(u * u)


_VALUE = {"quadratic": _quad_value, "tpoe": _tpoe_value}
_V_BATCH = {k: jax.jit(jax.vmap(f, in_axes=(None, 0))) for k, f in _VALUE.items()}
_VG_BATCH = {
    k: jax.jit(jax.vmap(jax.value_and_grad(f, argnums=1), in_axes=(None, 0))) for k, f in _VALUE.items()
}
_TPOE_HESS = jax.jit(jax.hessian(_tpoe_value, argnums=1))


@dataclass(frozen=True)
class Surrogate:
    """A frozen surrogate of the log likelihood, fitted in whitened coordinates.

    ``quadratic``:  s(theta) = c + b.u + 0.5 u^T A u  (A negative definite)
    ``tpoe``:       s(theta) = c + sum_k a_k f_k(u) - 0.5 conf |u|^2,
                    f_k(u) = -0.5 (nu + 1) log(1 + |u - mu_k|^2 / (nu r_k^2)), a_k >= 0
    with ``u = (theta - center) / scale``.
    """

    kind: str
    params: tuple

    @property
    def scale(self) -> np.ndarray:
        return np.asarray(self.params[1])

    def value(self, theta: jax.Array) -> jax.Array:
        return _V_BATCH[self.kind](self.params, theta)

    def grad(self, theta: jax.Array) -> jax.Array:
        return _VG_BATCH[self.kind](self.params, theta)[1]

    def max_curvature(self, theta_mean: np.ndarray) -> float:
        """Largest negative curvature in theta units (at the cloud mean for t-PoE)."""
        if self.kind == "quadratic":
            s = self.scale
            hess = np.asarray(self.params[4]) / s[:, None] / s[None, :]
        else:
            hess = np.asarray(_TPOE_HESS(self.params, jnp.asarray(theta_mean)))
        return float(max(-np.linalg.eigvalsh(hess).min(), 1e-3))


# ===========================================================================
# Weighted ridge / score-matching fits (single linear solve)
# ===========================================================================


def _ridge_solve(X: np.ndarray, y: np.ndarray, sw: np.ndarray, ridge: float) -> np.ndarray:
    """Weighted ridge least squares with an unpenalized intercept (column 0)."""
    Xw, yw = X * sw[:, None], y * sw
    AtA = Xw.T @ Xw
    reg = ridge * np.trace(AtA) / max(X.shape[1] - 1, 1) * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.lstsq(AtA + reg, Xw.T @ yw, rcond=None)[0]


def _value_and_score_solve(Xv, Xg, yv, yg, w, ridge):
    """Stack value rows and gradient (score) rows into one weighted solve."""
    n, d, n_par = Xg.shape
    sw = np.sqrt(w)
    X = np.concatenate([Xv, Xg.reshape(-1, n_par)], axis=0)
    y = np.concatenate([yv, yg.reshape(-1)], axis=0)
    return _ridge_solve(X, y, np.concatenate([sw, np.repeat(sw, d)]), ridge)


def _fit_quadratic(u, values, grads_u, w, ridge) -> tuple:
    """Symmetric quadratic: one coefficient per pair j <= k, so value and score rows agree."""
    n, d = u.shape
    jj, kk = np.triu_indices(d)
    half = np.where(jj == kk, 0.5, 1.0)
    n_par = 1 + d + len(jj)
    Xv = np.concatenate([np.ones((n, 1)), u, half * u[:, jj] * u[:, kk]], axis=1)
    Xg = np.zeros((n, d, n_par))
    Xg[:, np.arange(d), 1 + np.arange(d)] = 1.0
    for p, (j, k) in enumerate(zip(jj, kk)):  # d/du_j and d/du_k of the (j, k) feature
        Xg[:, j, 1 + d + p] += u[:, k]
        if j != k:
            Xg[:, k, 1 + d + p] += u[:, j]
    v_mean = float(np.sum(w * values))
    coef = _value_and_score_solve(Xv, Xg, values - v_mean, grads_u, w, ridge)
    A = np.zeros((d, d))
    A[jj, kk] = coef[1 + d :]
    A[kk, jj] = coef[1 + d :]
    evals, evecs = np.linalg.eigh(A)
    A = (evecs * np.minimum(evals, -0.5)) @ evecs.T  # proper-surrogate projection
    return (coef[0] + v_mean, coef[1 : 1 + d], A)


def _farthest_point_centers(u: np.ndarray, w: np.ndarray, n_centers: int) -> np.ndarray:
    chosen = [int(np.argmax(w))]
    d2 = np.sum((u - u[chosen[0]]) ** 2, axis=1)
    for _ in range(min(n_centers, len(u)) - 1):
        idx = int(np.argmax(d2 * w))
        chosen.append(idx)
        d2 = np.minimum(d2, np.sum((u - u[idx]) ** 2, axis=1))
    return u[np.asarray(chosen)]


def _fit_tpoe(u, values, grads_u, w, ridge, n_centers=6, confining=1e-2) -> tuple:
    centers = _farthest_point_centers(u, w, n_centers)
    diff = u[:, None, :] - centers[None, :, :]
    d2 = np.sum(diff**2, axis=-1)
    owner = np.argmin(d2, axis=1)
    radii = np.ones(len(centers))
    for k in range(len(centers)):  # weighted RMS distance of the particles each centre owns
        m = owner == k
        if m.any():
            radii[k] = np.sqrt(np.sum(w[m] * d2[m, k]) / max(w[m].sum(), 1e-12))
    radii = np.maximum(radii, 1e-2)
    denom = _TPOE_NU * radii**2
    f = -0.5 * (_TPOE_NU + 1.0) * np.log1p(d2 / denom)
    df = -(_TPOE_NU + 1.0) * diff / (denom[None, :, None] + d2[..., None])  # (n, K, d)

    n, d = u.shape
    Xv = np.concatenate([np.ones((n, 1)), f], axis=1)
    Xg = np.concatenate([np.zeros((n, d, 1)), np.transpose(df, (0, 2, 1))], axis=2)
    v_mean = float(np.sum(w * values))
    yv = values - v_mean + 0.5 * confining * np.sum(u * u, axis=1)
    coef = _value_and_score_solve(Xv, Xg, yv, grads_u + confining * u, w, ridge)
    coefs = np.maximum(coef[1:], 0.0)  # positive experts keep the PoE well behaved
    return (coef[0] + v_mean, coefs, centers, radii, confining)


def fit_surrogate(kind: str, theta, values, grads, weights, ridge: float = 1e-6) -> Surrogate:
    """Weighted value + score-matching fit in coordinates whitened by the cloud."""
    theta, values, grads = (np.asarray(a, dtype=np.float64) for a in (theta, values, grads))
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    center = w @ theta
    scale = np.sqrt(np.maximum(w @ (theta - center) ** 2, 1e-8))
    u = (theta - center) / scale
    grads_u = grads * scale  # chain rule: d/du = scale * d/dtheta
    if kind == "quadratic":
        rest = _fit_quadratic(u, values, grads_u, w, ridge)
    elif kind == "tpoe":
        rest = _fit_tpoe(u, values, grads_u, w, ridge)
    else:
        raise ValueError(f"unknown surrogate kind {kind!r}")
    params = tuple(jnp.asarray(p) for p in (center, scale, *rest))
    return Surrogate(kind=kind, params=params)


# ===========================================================================
# Inner kernel: HMC on the surrogate bridge p_0 exp(beta s)
# ===========================================================================


def _base_log_prob(theta, base_mean, base_sd):
    u = (theta - base_mean) / base_sd
    return -0.5 * jnp.sum(u * u, axis=-1) - jnp.sum(jnp.log(base_sd)) - 0.5 * theta.shape[-1] * _LOG2PI


def _base_grad(theta, base_mean, base_sd):
    return -(theta - base_mean) / base_sd**2


def _make_hmc_kernel(sur_value):
    vg_s = jax.value_and_grad(sur_value, argnums=1)

    def bridge_vg(params, theta):
        sur_params, beta, base_mean, base_sd = params
        s_val, s_grad = vg_s(sur_params, theta)
        return (
            _base_log_prob(theta, base_mean, base_sd) + beta * s_val,
            _base_grad(theta, base_mean, base_sd) + beta * s_grad,
        )

    def one(params, theta, key, eps):
        k1, k2 = jax.random.split(key)
        p0 = jax.random.normal(k1, theta.shape)
        val0, g = bridge_vg(params, theta)
        p = p0 + 0.5 * eps * g
        th = theta
        for i in range(_N_LEAPFROG):
            th = th + eps * p
            val, g = bridge_vg(params, th)
            p = p + (eps if i < _N_LEAPFROG - 1 else 0.5 * eps) * g
        log_acc = (val - 0.5 * jnp.sum(p * p)) - (val0 - 0.5 * jnp.sum(p0 * p0))
        acc = jnp.log(jax.random.uniform(k2)) < log_acc
        return jnp.where(acc, th, theta)

    return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, None)))


_HMC = {k: _make_hmc_kernel(f) for k, f in _VALUE.items()}


def _surrogate_hmc(sur, beta, base_mean, base_sd, theta, key, k_steps, eps):
    """K reversible HMC steps on p_0 exp(beta s); no exact oracle calls."""
    params = (sur.params, jnp.asarray(beta), jnp.asarray(base_mean), jnp.asarray(base_sd))
    for _ in range(k_steps):
        key, sub = jax.random.split(key)
        theta = _HMC[sur.kind](params, theta, jax.random.split(sub, theta.shape[0]), jnp.asarray(eps))
    return theta


def _step_size(sur: Surrogate, theta: np.ndarray, w: np.ndarray, beta: float, base_sd: np.ndarray) -> float:
    """Oracle-free step size from the frozen surrogate's curvature and the cloud spread."""
    mean = w @ theta
    cloud_var = float(np.mean(w @ (theta - mean) ** 2))
    curv = max(beta * sur.max_curvature(mean) + float(np.max(1.0 / base_sd**2)), 1.0 / max(cloud_var, 1e-6))
    return float(np.clip(0.30 / np.sqrt(curv), 1e-3, 0.5))


def _adapt_k(k_prev: int, r2: float, da_prev: float, k_min: int, k_max: int) -> int:
    """Oracle-free K rule: the frozen fit's gradient R^2 and the previous rung's DA rate."""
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
# SMC bookkeeping shared by the surrogate method and the exact baseline
# ===========================================================================


def _systematic_resample(rng: np.random.Generator, log_w: np.ndarray, n: int) -> np.ndarray:
    w = np.exp(log_w - np.logaddexp.reduce(log_w))
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    return np.minimum(np.searchsorted(cdf, (rng.random() + np.arange(n)) / n), len(w) - 1)


def _reweight(log_w: np.ndarray, lp: np.ndarray, dbeta: float) -> tuple[np.ndarray, float]:
    """Incremental weights exp(dbeta * l).  ``log_w`` is normalized on entry and exit."""
    log_w = log_w + dbeta * lp
    inc = float(np.logaddexp.reduce(log_w))
    return log_w - inc, inc


@dataclass
class SMCResult:
    particles: np.ndarray
    log_weights: np.ndarray
    log_z: float
    da_accept: np.ndarray
    k_steps: np.ndarray
    surrogate_r2: np.ndarray
    n_exact: int


def _init(oracle, base_mean, base_sd, n, seed):
    vg_fn = jax.jit(jax.vmap(oracle.value_and_grad))
    rng = np.random.default_rng(seed)
    theta = base_mean + base_sd * rng.standard_normal((n, base_mean.shape[0]))
    lp, grad = (np.asarray(a) for a in vg_fn(theta))
    return vg_fn, rng, theta, lp, grad


def tempered_smc(
    oracle,
    base_mean: np.ndarray,
    base_sd: np.ndarray,
    betas: np.ndarray,
    *,
    n_particles: int = 512,
    seed: int = 0,
    surrogate_kind: str = "quadratic",
    inner_steps: int = 6,
    k_min: int = 1,
    k_max: int = 12,
    ess_target: float = 0.5,
    recycle: bool = True,
) -> SMCResult:
    """Tempered SMC with a surrogate-compiled inner kernel and the exact DA filter."""
    base_mean, base_sd, betas = (np.asarray(a, dtype=np.float64) for a in (base_mean, base_sd, betas))
    assert betas[0] == 0.0 and betas[-1] == 1.0
    n = int(n_particles)
    exact0 = int(oracle.total_calls)
    vg_fn, rng, theta, lp, grad = _init(oracle, base_mean, base_sd, n, seed)
    key = jax.random.PRNGKey(seed)
    log_w = np.full(n, -np.log(n))
    log_z = 0.0
    k_steps, da_prev = int(inner_steps), 0.5
    rec = {"da": [], "k": [], "r2": []}

    for beta_prev, beta in zip(betas[:-1], betas[1:]):
        log_w, inc = _reweight(log_w, lp, beta - beta_prev)
        log_z += inc
        if 1.0 / np.sum(np.exp(2.0 * log_w)) < ess_target * n:
            idx = _systematic_resample(rng, log_w, n)
            theta, lp, grad = theta[idx], lp[idx], grad[idx]
            log_w = np.full(n, -np.log(n))
        w = np.exp(log_w)

        # Stage-frozen surrogate: fitted before this rung's mutation RNG is drawn.
        sur = fit_surrogate(surrogate_kind, theta, lp, grad, w)
        g_hat = np.asarray(sur.grad(theta))
        g_bar = w @ grad
        r2 = 1.0 - float(w @ np.sum((grad - g_hat) ** 2, 1)) / max(float(w @ np.sum((grad - g_bar) ** 2, 1)), 1e-12)
        k_steps = _adapt_k(k_steps, r2, da_prev, k_min, k_max)
        eps = _step_size(sur, theta, w, beta, base_sd)

        key, sub = jax.random.split(key)
        theta_star = np.asarray(_surrogate_hmc(sur, beta, base_mean, base_sd, jnp.asarray(theta), sub, k_steps, eps))

        # One batched exact evaluation + exact delayed-acceptance filter.
        lp_star, grad_star = (np.asarray(a) for a in vg_fn(theta_star))
        log_alpha = beta * ((lp_star - np.asarray(sur.value(theta_star))) - (lp - np.asarray(sur.value(theta))))
        log_alpha = np.minimum(np.nan_to_num(log_alpha, nan=-np.inf), 0.0)
        if recycle:
            # Rao-Blackwellized DA step: keep both states with weights (1-alpha) and alpha,
            # then resample N of the 2N (same expectation as the accept/reject step).
            alpha = np.exp(log_alpha)
            log_aug = np.concatenate([log_w + np.log1p(-np.minimum(alpha, 1.0 - 1e-12)), log_w + log_alpha])
            idx = _systematic_resample(rng, log_aug, n)
            theta = np.concatenate([theta, theta_star])[idx]
            lp = np.concatenate([lp, lp_star])[idx]
            grad = np.concatenate([grad, grad_star])[idx]
            log_w = np.full(n, -np.log(n))
            da_rate = float(np.mean(alpha))
        else:
            acc = np.log(rng.random(n)) < log_alpha
            theta = np.where(acc[:, None], theta_star, theta)
            lp = np.where(acc, lp_star, lp)
            grad = np.where(acc[:, None], grad_star, grad)
            da_rate = float(np.mean(acc))

        rec["da"].append(da_rate)
        rec["k"].append(k_steps)
        rec["r2"].append(r2)
        da_prev = da_rate

    return SMCResult(
        particles=theta,
        log_weights=log_w,
        log_z=log_z,
        da_accept=np.asarray(rec["da"]),
        k_steps=np.asarray(rec["k"], dtype=np.int64),
        surrogate_r2=np.asarray(rec["r2"]),
        n_exact=int(oracle.total_calls) - exact0,
    )


# ===========================================================================
# Baselines
# ===========================================================================


def exact_tempered_smc(
    oracle,
    base_mean: np.ndarray,
    base_sd: np.ndarray,
    betas: np.ndarray,
    *,
    n_particles: int = 512,
    seed: int = 0,
    n_mutation: int = 4,
    ess_target: float = 0.5,
) -> SMCResult:
    """Standard tempered SMC with exact diagonally preconditioned MALA mutation."""
    base_mean, base_sd, betas = (np.asarray(a, dtype=np.float64) for a in (base_mean, base_sd, betas))
    n = int(n_particles)
    exact0 = int(oracle.total_calls)
    vg_fn, rng, theta, lp, grad = _init(oracle, base_mean, base_sd, n, seed)
    log_w = np.full(n, -np.log(n))
    log_z, eps = 0.0, 0.3
    rec = []

    def tempered(th, l, g, beta):
        return (
            np.asarray(_base_log_prob(th, base_mean, base_sd)) + beta * l,
            _base_grad(th, base_mean, base_sd) + beta * g,
        )

    for beta_prev, beta in zip(betas[:-1], betas[1:]):
        log_w, inc = _reweight(log_w, lp, beta - beta_prev)
        log_z += inc
        if 1.0 / np.sum(np.exp(2.0 * log_w)) < ess_target * n:
            idx = _systematic_resample(rng, log_w, n)
            theta, lp, grad = theta[idx], lp[idx], grad[idx]
            log_w = np.full(n, -np.log(n))

        prec = np.maximum(np.std(theta, axis=0), 1e-4) ** 2
        lp_b, g_b = tempered(theta, lp, grad, beta)
        accs = []
        for _ in range(n_mutation):
            mean_f = theta + 0.5 * eps**2 * prec * g_b
            prop = mean_f + eps * np.sqrt(prec) * rng.standard_normal(theta.shape)
            lp_p, g_p = (np.asarray(a) for a in vg_fn(prop))
            lp_bp, g_bp = tempered(prop, lp_p, g_p, beta)
            mean_r = prop + 0.5 * eps**2 * prec * g_bp
            log_q_f = -0.5 * np.sum((prop - mean_f) ** 2 / prec, axis=1) / eps**2
            log_q_r = -0.5 * np.sum((theta - mean_r) ** 2 / prec, axis=1) / eps**2
            acc = np.log(rng.random(n)) < (lp_bp - lp_b + log_q_r - log_q_f)
            a2 = acc[:, None]
            theta, grad, g_b = np.where(a2, prop, theta), np.where(a2, g_p, grad), np.where(a2, g_bp, g_b)
            lp, lp_b = np.where(acc, lp_p, lp), np.where(acc, lp_bp, lp_b)
            accs.append(float(np.mean(acc)))
        rec.append(float(np.mean(accs)))
        eps = float(np.clip(eps * np.exp(0.2 * (rec[-1] - 0.55)), 1e-3, 2.0))

    return SMCResult(
        particles=theta,
        log_weights=log_w,
        log_z=log_z,
        da_accept=np.asarray(rec),
        k_steps=np.full(len(rec), n_mutation, dtype=np.int64),
        surrogate_r2=np.zeros(len(rec)),
        n_exact=int(oracle.total_calls) - exact0,
    )


def da_mcmc_reference(
    oracle,
    base_mean: np.ndarray,
    base_sd: np.ndarray,
    *,
    n_exact: int,
    inner_steps: int = 5,
    seed: int = 0,
    surrogate_kind: str = "quadratic",
) -> dict:
    """Single-chain delayed-acceptance MCMC on p_0 exp(l) (the #07 comparator, no cloud).

    Spends ``n_exact`` exact evaluations, one per iteration.  The first quarter is
    adaptation: exact random-walk MH with a Robbins-Monro scale, then DA steps whose
    quadratic surrogate is refitted from the chain history every 20 iterations.  After
    adaptation the surrogate and step size are frozen, so the kept draws come from an
    exact pi-invariant chain.
    """
    base_mean, base_sd = np.asarray(base_mean, dtype=np.float64), np.asarray(base_sd, dtype=np.float64)
    exact0 = int(oracle.total_calls)
    vg_fn = jax.jit(jax.vmap(oracle.value_and_grad))
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    d = base_mean.shape[0]

    def log_post(th, l):
        return float(_base_log_prob(th, base_mean, base_sd)) + l

    def eval_one(th):
        v, g = vg_fn(th[None, :])
        return float(v[0]), np.asarray(g[0])

    theta = base_mean + base_sd * rng.standard_normal(d)
    lp, grad = eval_one(theta)
    n_steps = int(n_exact) - 1
    burn = n_steps // 4
    rw_log_scale = np.log(2.38 / np.sqrt(d))
    hist = ([theta], [lp], [grad])
    sur, eps, draws, n_acc = None, 0.1, [], 0

    for t in range(n_steps):
        if t < burn and t >= 64 and t % 20 == 0:
            ct, cl, cg = (np.asarray(h[-600:]) for h in hist)
            sur = fit_surrogate(surrogate_kind, ct, cl, cg, np.full(len(ct), 1.0 / len(ct)))
            eps = _step_size(sur, ct, np.full(len(ct), 1.0 / len(ct)), 1.0, base_sd)
        if sur is None:  # exact random-walk MH
            prop = theta + np.exp(rw_log_scale) * base_sd * rng.standard_normal(d)
            lp_p, g_p = eval_one(prop)
            log_a = min(0.0, log_post(prop, lp_p) - log_post(theta, lp))
            rw_log_scale += (np.exp(log_a) - 0.3) / np.sqrt(t + 1.0)
        else:  # surrogate HMC proposal + exact DA filter
            key, sub = jax.random.split(key)
            prop = np.asarray(_surrogate_hmc(sur, 1.0, base_mean, base_sd, jnp.asarray(theta[None]), sub, inner_steps, eps))[0]
            lp_p, g_p = eval_one(prop)
            s_p, s_c = (float(sur.value(jnp.asarray(x[None]))[0]) for x in (prop, theta))
            log_a = (lp_p - s_p) - (lp - s_c)
        if np.log(rng.random()) < log_a:
            theta, lp, grad = prop, lp_p, g_p
            n_acc += t >= burn
        for h, x in zip(hist, (theta, lp, grad)):
            h.append(x)
        if t >= burn:
            draws.append(theta)

    return {
        "draws": np.asarray(draws),
        "accept_rate": n_acc / max(n_steps - burn, 1),
        "n_exact": int(oracle.total_calls) - exact0,
    }
