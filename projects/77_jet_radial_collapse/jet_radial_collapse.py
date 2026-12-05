"""[MUTABLE] Taylor-Mode AD Radial-Ray Collapse via ``jax.experimental.jet``.

Paradigm: Mahalanobis polar coordinates ``theta = mu + L @ (r * u)`` with ``u``
uniform on the unit sphere and ``t = log r in (-inf, +inf)``.

1. **Center & whitening**: candidates {origin, short-Adam MAP}; full-matrix
   Laplace whitening ``L`` from finite-difference Hessian probes.
2. **Taylor-ray collapse**: along ``N_RAYS`` random Mahalanobis directions we
   propagate a 1D Taylor series of ``g(r) = log_p(mu + L r u)`` with
   ``jax.experimental.jet`` (exact directional derivatives), solve for the
   radial shell peak ``r*(u)`` in log-radius by damped Newton on
   ``h'(t) = r g'(r) + d = 0`` (the exact ``r^{d-1}`` polar Jacobian folded
   in), and read the radial log-curvature ``h''(t*)`` for a per-ray
   untruncated two-component Gaussian scale pyramid in ``t`` (core + wide).
   Because the components in ``t = log r`` are untruncated on ``(-inf, +inf)``,
   the radial density has full support ``r in (0, +inf)`` and integrates to 1
   analytically with no truncation-masking error.
3. **Kernel-coupled radial mixture**: direction-dependent mixture weights
   ``W_k(u) ~ exp(kappa * u.u_k) * Z_k`` couple radius to direction. The polar
   density is exactly normalized for every ``kappa``:
   ``log q(theta) = logsumexp_{c,k}[kappa u.u_k + log Z_k + log w_c + log q_{c,k}(t)]
   - logsumexp_k[kappa u.u_k + log Z_k] - log S_{d-1} - d t - log|det L|``.
4. **Unbiased pilot selection & fresh final draw**: ``(mu, L, kappa)`` and up
   to two moment re-whitening rounds are selected on pilot draws using a
   dedicated pilot PRNG key ``k_pilot``. Once the proposal is frozen, the
   returned ``(samples, log_q)`` are drawn fresh and i.i.d. with an independent
   PRNG key ``k_final``, eliminating adaptive selection bias.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import jet
from scipy.special import logsumexp as sp_logsumexp

from shared.gates import CountedTarget

# Generic algorithm constants (target-agnostic).
_N_MAP_STEPS = 60
_MAP_LR = 0.05
_FD_EPS = 1e-3
_N_RAYS = 128
_N_NEWTON = 6
_Z_TEMP = 1.0  # softmax temperature on per-ray mass logits
_T_CENTER_LO = math.log(0.02)
_T_CENTER_HI = math.log(40.0)
_S2_MIN = 0.03**2
_S2_MAX = 1.0**2
_WIDE_MULT = 2.8
_WIDE_W = 0.18
_EIG_REL_FLOOR = 1e-10
_MOMENT_CLIP = 3.0  # re-whitening factor clip per coordinate


def _adam_map(vmap_vag, dim: int) -> np.ndarray:
    """Short Adam ascent on log_prob from the origin reusing vmap_vag."""
    theta = np.zeros(dim, dtype=np.float64)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    for step in range(1, _N_MAP_STEPS + 1):
        _, grad = vmap_vag(jnp.asarray(theta[None, :], dtype=jnp.float64))
        g = np.clip(np.asarray(grad[0], dtype=np.float64), -100.0, 100.0)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g**2)
        theta = theta + _MAP_LR * (m / (1.0 - 0.9**step)) / (
            np.sqrt(v / (1.0 - 0.999**step)) + 1e-8
        )
    return theta


def _dense_whitening(vmap_vag, center: np.ndarray, dim: int) -> np.ndarray:
    """Full-matrix Laplace whitening ``L`` (cholesky of inverse neg-Hessian)."""
    rng = np.random.default_rng(1234567)
    probes = np.where(rng.standard_normal((dim, dim)) > 0.0, 1.0, -1.0)
    eps = _FD_EPS
    pts = np.vstack([center[None, :], center[None, :] + eps * probes.T])
    _, grads = vmap_vag(jnp.asarray(pts, dtype=jnp.float64))
    grads_np = np.asarray(grads, dtype=np.float64)
    g0 = grads_np[0]
    g_plus = grads_np[1:]
    G = (g_plus - g0[None, :]).T / eps
    H = np.linalg.solve(probes.T, G.T).T
    H = 0.5 * (H + H.T)
    lam, Q = np.linalg.eigh(-H)
    floor = max(_EIG_REL_FLOOR * float(np.max(np.abs(lam))), 1e-12)
    lam = np.clip(lam, floor, None)
    precision = (Q / lam) @ Q.T
    try:
        L = np.linalg.cholesky(precision)
        if not np.all(np.isfinite(L)):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.diag(precision)))
    return np.asarray(L, dtype=np.float64)


def _eval_polar_logq(t_pts, u_pts, L, U, t_stars, s_s, log_zs, kappa, d: int):
    """Exact normalized log_q(theta) for untruncated Gaussian core+wide in t=log r."""
    log_2pi = jnp.log(2.0 * jnp.pi)
    log_surf = jnp.asarray(
        math.log(2.0) + 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d),
        dtype=jnp.float64,
    )
    log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
    comp_logits = kappa * (u_pts @ U.T) + _Z_TEMP * log_zs[None, :]

    z_all = (t_pts[:, None] - t_stars[None, :]) / s_s[None, :]
    core = -0.5 * z_all**2 - jnp.log(s_s[None, :]) - 0.5 * log_2pi + math.log(1.0 - _WIDE_W)
    s_wide = s_s[None, :] * _WIDE_MULT
    z_wide = z_all / _WIDE_MULT
    wid = -0.5 * z_wide**2 - jnp.log(s_wide) - 0.5 * log_2pi + math.log(_WIDE_W)

    num = jnp.stack([core, wid], axis=0) + comp_logits[None, :, :]
    return (
        jax.scipy.special.logsumexp(num, axis=(0, 2))
        - jax.scipy.special.logsumexp(comp_logits, axis=1)
        - log_surf
        - d * t_pts
        - log_det_L
    )


@functools.partial(jax.jit, static_argnums=(8, 9))
def _sample_from_rays(mu, L, U, t_stars, s_s, log_zs, kappa, key_samp, n_draws: int, d: int):
    """Draw fresh i.i.d. samples from the frozen radial mixture and evaluate exact log_q."""
    k1, k2, k3, k4 = jax.random.split(key_samp, 4)
    u = jax.random.normal(k1, (n_draws, d), dtype=jnp.float64)
    u = u / jnp.linalg.norm(u, axis=-1, keepdims=True)
    comp_logits = kappa * (u @ U.T) + _Z_TEMP * log_zs[None, :]
    kidx = jax.random.categorical(k2, comp_logits, shape=(n_draws,))
    comp_pick = jax.random.uniform(k3, (n_draws,), dtype=jnp.float64)
    s_pick = s_s[kidx] * jnp.where(comp_pick < _WIDE_W, _WIDE_MULT, 1.0)

    # Untruncated Gaussian in t = log r => full support r in (0, +inf).
    z_samp = jax.random.normal(k4, (n_draws,), dtype=jnp.float64)
    t_samp = t_stars[kidx] + s_pick * z_samp
    r_samp = jnp.exp(t_samp)
    samples = mu[None, :] + r_samp[:, None] * (u @ L.T)
    log_q = _eval_polar_logq(t_samp, u, L, U, t_stars, s_s, log_zs, kappa, d)
    return samples, log_q


@functools.partial(jax.jit, static_argnums=(8,))
def radial_logq(theta, mu, L, U, t_stars, s_s, log_zs, kappa, d: int):
    """Exact normalized radial-mixture log_q at arbitrary points theta."""
    y = jnp.linalg.solve(L, (theta - mu[None, :]).T).T
    r_y = jnp.linalg.norm(y, axis=-1)
    t_pts = jnp.log(r_y)
    u_pts = y / r_y[:, None]
    return _eval_polar_logq(t_pts, u_pts, L, U, t_stars, s_s, log_zs, kappa, d)


def _make_fit_rays(counted_log_prob, raw_log_prob, dim: int):
    """Build jitted N_RAYS 1D Taylor-mode AD ray-fitting function."""
    d = dim
    t_lo = jnp.asarray(_T_CENTER_LO, dtype=jnp.float64)
    t_hi = jnp.asarray(_T_CENTER_HI, dtype=jnp.float64)
    s2_min = jnp.asarray(_S2_MIN, dtype=jnp.float64)
    s2_max = jnp.asarray(_S2_MAX, dtype=jnp.float64)

    def fit_rays(mu, L, key_rays):
        U = jax.random.normal(key_rays, (_N_RAYS, d), dtype=jnp.float64)
        U = U / jnp.linalg.norm(U, axis=-1, keepdims=True)
        Vd = (L @ U.T).T

        def ray_fit(v):
            def ray_jet(r):
                # Meter every jet evaluation through counted_log_prob; run
                # jax.experimental.jet on raw_log_prob because JAX jet cannot
                # trace through CountedTarget's custom_vjp wrapper.
                lp_counted = counted_log_prob(mu + r * v)

                def fun(rr):
                    return raw_log_prob(mu + rr * v)

                _, (g1, g2) = jet.jet(fun, (r,), ((jnp.asarray(1.0), jnp.asarray(0.0)),))
                return lp_counted, g1, g2

            def newton_body(t, _):
                r = jnp.exp(t)
                _, g1, g2 = ray_jet(r)
                # h(t) = g(e^t) + d*t  (r^{d-1} polar Jacobian in log-radius)
                h1 = r * g1 + d
                h2 = r * g1 + (r**2) * g2
                h2_safe = jnp.where(h2 < -1e-8, h2, -1e-8)
                step = jnp.clip(-h1 / h2_safe, -1.0, 1.0)
                t_next = jnp.clip(t + step, t_lo, t_hi)
                return t_next, None

            t_init = 0.5 * jnp.log(jnp.asarray(d, dtype=jnp.float64))
            t_star, _ = jax.lax.scan(newton_body, t_init, None, length=_N_NEWTON)
            r_star = jnp.exp(t_star)
            lp_star, g1s, g2s = ray_jet(r_star)
            h2_star = r_star * g1s + (r_star**2) * g2s
            h2_safe = jnp.where(h2_star < -1e-8, h2_star, -1e-8)
            s2 = jnp.clip(-1.0 / h2_safe, s2_min, s2_max)
            log_z = lp_star + d * t_star + 0.5 * jnp.log(s2)
            return t_star, jnp.sqrt(s2), log_z

        t_stars, s_s, log_zs = jax.vmap(ray_fit)(Vd)
        return U, t_stars, s_s, log_zs

    return jax.jit(fit_rays)


def fit_and_sample(
    counted_target: CountedTarget,
    dim: int,
    n_samples: int = 1024,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a tractable radial proposal and return fresh i.i.d. ``(samples, exact_log_q)``."""
    root_key = jax.random.PRNGKey(seed)
    k_rays, k_pilot, k_final = jax.random.split(root_key, 3)
    ct = counted_target

    vmap_vag = jax.jit(jax.vmap(ct.value_and_grad))
    mu_map = _adam_map(vmap_vag, dim)
    zero = np.zeros(dim, dtype=np.float64)
    candidates = [
        (zero, _dense_whitening(vmap_vag, zero, dim)),
        (mu_map, _dense_whitening(vmap_vag, mu_map, dim)),
    ]
    kappas = (0.0, max(dim / 4.0, 1.0), max(float(dim), 8.0))

    raw_lp = ct.target.log_prob if hasattr(ct, "target") else ct.log_prob
    fit_rays_fn = _make_fit_rays(ct.log_prob, raw_lp, dim)
    pilot_lp_fn = jax.jit(jax.vmap(ct.log_prob))

    def run_pilots(cands, p_key):
        best = None
        for idx_c, (mu, L) in enumerate(cands):
            mu_j = jnp.asarray(mu, dtype=jnp.float64)
            L_j = jnp.asarray(L, dtype=jnp.float64)
            # Fit rays once per (mu, L); reuse across all kappa values.
            rays = fit_rays_fn(mu_j, L_j, jax.random.fold_in(k_rays, idx_c))
            U, t_stars, s_s, log_zs = rays
            for idx_k, kap in enumerate(kappas):
                sk = jax.random.fold_in(p_key, idx_c * 16 + idx_k)
                samples, log_q = _sample_from_rays(
                    mu_j, L_j, U, t_stars, s_s, log_zs, jnp.asarray(kap, dtype=jnp.float64), sk, n_samples, dim
                )
                samples_np = np.asarray(samples, dtype=np.float64)
                log_q_np = np.asarray(log_q, dtype=np.float64)
                log_p_np = np.asarray(pilot_lp_fn(samples), dtype=np.float64)
                log_w = log_p_np - log_q_np
                w = np.exp(log_w - sp_logsumexp(log_w))
                ess = float(1.0 / np.sum(w**2))
                if best is None or ess > best[0]:
                    best = (ess, samples_np, w, mu, L, kap, rays)
        return best

    ess, pilot_x, pilot_w, mu, L, kap, best_rays = run_pilots(candidates, k_pilot)

    # Up to 2 rounds of moment re-whitening on pilot draws only (ESS-gated).
    for rnd in range(2):
        unweighted_std = pilot_x.std(axis=0)
        centered = pilot_x - np.average(pilot_x, axis=0, weights=pilot_w)
        weighted_std = np.sqrt(np.sum(pilot_w[:, None] * centered**2, axis=0))
        ratios = np.clip(
            weighted_std / np.maximum(unweighted_std, 1e-12),
            1.0 / _MOMENT_CLIP,
            _MOMENT_CLIP,
        )
        if np.allclose(ratios, 1.0, atol=0.02):
            break
        mu2 = ratios * mu
        L2 = np.diag(ratios) @ L
        ess2, px2, pw2, mu2b, L2b, kap2, rays2 = run_pilots(
            [(mu2, L2)], jax.random.fold_in(k_pilot, 100 + rnd)
        )
        if ess2 > ess:
            ess, pilot_x, pilot_w, mu, L, kap, best_rays = (
                ess2,
                px2,
                pw2,
                mu2b,
                L2b,
                kap2,
                rays2,
            )
        else:
            break

    # Draw fresh i.i.d. samples from the frozen final proposal with independent key k_final.
    U, t_stars, s_s, log_zs = best_rays
    final_samples, final_log_q = _sample_from_rays(
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(L, dtype=jnp.float64),
        U,
        t_stars,
        s_s,
        log_zs,
        jnp.asarray(kap, dtype=jnp.float64),
        k_final,
        n_samples,
        dim,
    )
    return np.asarray(final_samples, dtype=np.float64), np.asarray(final_log_q, dtype=np.float64)
