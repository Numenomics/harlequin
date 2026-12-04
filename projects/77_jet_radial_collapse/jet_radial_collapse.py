"""[MUTABLE] Taylor-Mode AD Radial-Ray Collapse via ``jax.experimental.jet``.

Mahalanobis polar proposal: ``theta = mu + r * L @ u`` with ``u`` uniform on the
unit sphere and ``t = log r``.  Along each of ``N_RAYS`` random Mahalanobis
directions we propagate a 1D Taylor series of ``g(r) = log_p(mu + L r u)`` with
``jax.experimental.jet`` (exact directional derivatives), solve for the radial
shell peak ``r*(u)`` in log-radius by damped Newton on
``h'(t) = r g'(r) + d = 0`` (the exact ``r^{d-1}`` polar Jacobian folded in),
and read the radial log-curvature ``h''(t*)`` for a per-ray lognormal core.
The final proposal is the exact normalized mixture of the per-ray radial
densities: sampling uses fresh uniform directions per draw and ``log_q`` is

    log q(theta) = log mix_t(t) - log S_{d-1} - d * t - log|det L| - log trunc,

which is the exact push-forward of ``(k, u, t)`` through the polar bijection
(volume element ``|det L| e^{t d}``), so importance weights ``p/q`` are exact.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import jet

from shared.gates import CountedTarget

# Generic algorithm constants (target-agnostic).
_N_MAP_STEPS = 60
_MAP_LR = 0.05
_FD_EPS = 1e-3
_N_SCORE_PROBES = 16
_SCALE_MIN = 0.05
_SCALE_MAX = 5.0
_N_RAYS = 48
_N_NEWTON = 6
_T_LO = math.log(0.02)
_T_HI = math.log(30.0)
_S2_MIN = 0.03**2
_S2_MAX = 1.2**2
_Z_TRUNC = 6.0
_EIG_REL_FLOOR = 1e-10


def _adam_map(value_and_grad, dim: int) -> np.ndarray:
    """Short Adam ascent on log_prob from the origin (generic, bounded steps)."""
    theta = jnp.zeros(dim, dtype=jnp.float64)
    m = jnp.zeros(dim, dtype=jnp.float64)
    v = jnp.zeros(dim, dtype=jnp.float64)
    for step in range(1, _N_MAP_STEPS + 1):
        _, grad = value_and_grad(theta)
        g = jnp.clip(grad, -100.0, 100.0)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g**2)
        theta = theta + _MAP_LR * (m / (1.0 - 0.9**step)) / (
            jnp.sqrt(v / (1.0 - 0.999**step)) + 1e-8
        )
    return np.asarray(theta, dtype=np.float64)


def _diag_scales_fd(value_and_grad, center: np.ndarray, dim: int) -> np.ndarray:
    """Diagonal-Hessian scales at ``center`` via central finite differences."""
    eps = _FD_EPS
    scales = np.empty(dim, dtype=np.float64)
    for j in range(dim):
        e = np.zeros(dim)
        e[j] = 1.0
        _, g_plus = value_and_grad(jnp.asarray(center + eps * e, dtype=jnp.float64))
        _, g_minus = value_and_grad(jnp.asarray(center - eps * e, dtype=jnp.float64))
        curv = -float((np.asarray(g_plus) - np.asarray(g_minus)) / (2.0 * eps) @ e)
        scales[j] = 1.0 / math.sqrt(max(curv, 1e-12))
    return np.clip(scales, _SCALE_MIN, _SCALE_MAX)


def _typicality_score(log_prob, center: np.ndarray, scales: np.ndarray, key) -> float:
    """Mean log_p over whitened Gaussian probes: favors typical-set centers."""
    z = jax.random.normal(key, (_N_SCORE_PROBES, center.shape[0]), dtype=jnp.float64)
    pts = center[None, :] + z * jnp.asarray(scales, dtype=jnp.float64)[None, :]
    lps = [float(log_prob(pts[i])) for i in range(_N_SCORE_PROBES)]
    return float(np.mean(lps))


def _dense_whitening(value_and_grad, center: np.ndarray, dim: int) -> np.ndarray:
    """Full-matrix Laplace whitening ``L`` (cholesky of inverse neg-Hessian)."""
    rng = np.random.default_rng(1234567)
    probes = np.where(rng.standard_normal((dim, dim)) > 0.0, 1.0, -1.0)
    eps = _FD_EPS
    G = np.empty((dim, dim), dtype=np.float64)
    for j in range(dim):
        _, g_plus = value_and_grad(jnp.asarray(center + eps * probes[:, j], dtype=jnp.float64))
        _, g_minus = value_and_grad(jnp.asarray(center - eps * probes[:, j], dtype=jnp.float64))
        G[:, j] = (np.asarray(g_plus) - np.asarray(g_minus)) / (2.0 * eps)
    H = np.linalg.solve(probes.T, G.T).T  # G = H @ probes  =>  H = G probes^{-1}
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


def _make_ray_stage(log_prob, dim: int, n_samples: int):
    """Jitted (mu, L, key) -> (samples, log_q). Uses ``jet`` along every ray."""
    d = dim
    log_2pi = jnp.log(2.0 * jnp.pi)
    t_lo = jnp.asarray(_T_LO, dtype=jnp.float64)
    t_hi = jnp.asarray(_T_HI, dtype=jnp.float64)
    s2_min = jnp.asarray(_S2_MIN, dtype=jnp.float64)
    s2_max = jnp.asarray(_S2_MAX, dtype=jnp.float64)
    z_trunc = jnp.asarray(_Z_TRUNC, dtype=jnp.float64)
    log_trunc = jnp.log(
        float(jax.scipy.special.ndtr(_Z_TRUNC) - jax.scipy.special.ndtr(-_Z_TRUNC))
    )
    log_surf = jnp.asarray(
        math.log(2.0) + 0.5 * d * math.log(math.pi) - float(jax.scipy.special.gammaln(0.5 * d)),
        dtype=jnp.float64,
    )

    def ray_stage(mu, L, key):
        log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
        U = jax.random.normal(key, (_N_RAYS, d), dtype=jnp.float64)
        U = U / jnp.linalg.norm(U, axis=-1, keepdims=True)
        Vd = (L @ U.T).T

        def ray_fit(v):
            # Exact 1D Taylor data of g(r) = log_p(mu + r v) at radius r via jet.
            def ray_jet(r):
                def fun(rr):
                    return log_prob(mu + rr * v)

                _, (g1, g2) = jet.jet(fun, (r,), ((jnp.asarray(1.0), jnp.asarray(0.0)),))
                return g1, g2

            def newton_body(t, _):
                r = jnp.exp(t)
                g1, g2 = ray_jet(r)
                # h(t) = g(e^t) + d*t  (r^{d-1} Jacobian in log-radius)
                h1 = r * g1 + d
                h2 = r * g1 + (r**2) * g2
                h2_safe = jnp.where(h2 < -1e-8, h2, -1e-8)
                step = jnp.clip(-h1 / h2_safe, -1.0, 1.0)
                t_next = jnp.clip(t + step, t_lo, t_hi)
                return t_next, None

            t_init = 0.5 * jnp.log(jnp.asarray(d, dtype=jnp.float64))
            t_star, _ = jax.lax.scan(newton_body, t_init, None, length=_N_NEWTON)
            g1s, g2s = ray_jet(jnp.exp(t_star))
            h2_star = jnp.exp(t_star) * g1s + (jnp.exp(t_star) ** 2) * g2s
            h2_safe = jnp.where(h2_star < -1e-8, h2_star, -1e-8)
            s2 = jnp.clip(-1.0 / h2_safe, s2_min, s2_max)
            return t_star, jnp.sqrt(s2)

        _, fits = jax.lax.scan(lambda _, v: (None, ray_fit(v)), None, Vd)
        t_stars, s_s = fits

        # Mixture-of-rays radial proposal; fresh uniform direction per draw.
        kidx = jax.random.randint(
            jax.random.fold_in(key, 3), (n_samples,), 0, _N_RAYS
        )
        u = jax.random.normal(jax.random.fold_in(key, 4), (n_samples, d), dtype=jnp.float64)
        u = u / jnp.linalg.norm(u, axis=-1, keepdims=True)
        z = jnp.clip(
            jax.random.normal(jax.random.fold_in(key, 5), (n_samples,), dtype=jnp.float64),
            -z_trunc,
            z_trunc,
        )
        t_samp = t_stars[kidx] + s_s[kidx] * z
        r_samp = jnp.exp(t_samp)
        samples = mu[None, :] + r_samp[:, None] * (u @ L.T)

        # log q(theta): mixture of per-ray lognormals over t, exact polar Jacobian.
        z_all = (t_samp[:, None] - t_stars[None, :]) / s_s[None, :]
        comp = -0.5 * z_all**2 - jnp.log(s_s)[None, :] - 0.5 * log_2pi
        log_mix = jax.scipy.special.logsumexp(comp - math.log(_N_RAYS), axis=-1)
        log_q = log_mix - log_surf - d * t_samp - log_det_L - log_trunc
        return samples, log_q

    return jax.jit(ray_stage)


def fit_and_sample(
    counted_target: CountedTarget,
    dim: int,
    n_samples: int = 1024,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a tractable radial proposal and return ``(samples, exact_log_q)``."""
    key = jax.random.PRNGKey(seed)

    # Candidate centers: origin and short-Adam MAP (mode can be a thin spike).
    mu_map = _adam_map(counted_target.value_and_grad, dim)
    zero = np.zeros(dim, dtype=np.float64)
    scales0 = _diag_scales_fd(counted_target.value_and_grad, zero, dim)
    scales_map = _diag_scales_fd(counted_target.value_and_grad, mu_map, dim)
    score0 = _typicality_score(counted_target.log_prob, zero, scales0, jax.random.fold_in(key, 11))
    score_map = _typicality_score(
        counted_target.log_prob, mu_map, scales_map, jax.random.fold_in(key, 12)
    )
    if score_map > score0:
        mu, scales = mu_map, scales_map
    else:
        mu, scales = zero, scales0

    L = _dense_whitening(counted_target.value_and_grad, mu, dim)

    stage = _make_ray_stage(counted_target.log_prob, dim, n_samples)
    samples, log_q = stage(jnp.asarray(mu, dtype=jnp.float64), L, key)
    return np.asarray(samples, dtype=np.float64), np.asarray(log_q, dtype=np.float64)
