"""[MUTABLE] Taylor-Mode AD Radial-Ray Collapse via ``jax.experimental.jet``.

Paradigm: Mahalanobis polar coordinates ``theta = mu + L @ (r * u)`` with ``u``
uniform on the unit sphere and ``t = log r``.

1. **Center & whitening**: candidates {origin, short-Adam MAP}; full-matrix
   Laplace whitening ``L`` from finite-difference Hessian probes.
2. **Taylor-ray collapse**: along ``N_RAYS`` random Mahalanobis directions we
   propagate a 1D Taylor series of ``g(r) = log_p(mu + L r u)`` with
   ``jax.experimental.jet`` (exact directional derivatives), solve for the
   radial shell peak ``r*(u)`` in log-radius by damped Newton on
   ``h'(t) = r g'(r) + d = 0`` (the exact ``r^{d-1}`` polar Jacobian folded
   in), and read the radial log-curvature ``h''(t*)`` for a per-ray
   two-component Gaussian scale pyramid in ``t`` (core + wide).
3. **Kernel-coupled radial mixture**: direction-dependent mixture weights
   ``W_k(u) ~ exp(kappa * u.u_k)`` couple radius to direction (kappa = 0 gives
   the plain direction-average).  The polar density
   ``q_polar(t, u) = phi(u) * sum_k W_k(u) Z_k q_k(t) / sum_k W_k(u) Z_k`` is
   exactly normalized for every kappa, and ``log_q`` is exact:
   ``log q(theta) = logsumexp_k[kappa u.u_k + log Z_k + log q_k(t)] -
   logsumexp_k[kappa u.u_k + log Z_k] - log S_{d-1} - d t - log|det L|``.
4. **Exact IS polishing**: (center, kappa) is picked by realized importance
   sampling ESS of the exact pilot proposal, and the whitening undergoes up
   to two moment re-whitening rounds (importance-weighted vs raw coordinate
   spreads, kept only when the realized ESS improves).  Everything returned
   remains an exactly normalized proposal ``(samples, log_q)``.
"""

from __future__ import annotations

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
_SCALE_MIN = 0.05
_SCALE_MAX = 5.0
_N_RAYS = 128
_N_NEWTON = 6
_Z_TEMP = 1.0  # softmax temperature on per-ray mass logits
_T_LO = math.log(0.02)
_T_HI = math.log(40.0)
_S2_MIN = 0.03**2
_S2_MAX = 1.2**2
_WIDE_MULT = 3.2
_WIDE_W = 0.18
_Z_TRUNC = 6.0
_EIG_REL_FLOOR = 1e-10
_KDE_LAMBDA = 0.5
_MOMENT_CLIP = 3.0  # re-whitening factor clip per coordinate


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


def _dense_whitening(value_and_grad, center: np.ndarray, dim: int) -> np.ndarray:
    """Full-matrix Laplace whitening ``L`` (cholesky of inverse neg-Hessian)."""
    rng = np.random.default_rng(1234567)
    probes = np.where(rng.standard_normal((dim, dim)) > 0.0, 1.0, -1.0)
    eps = _FD_EPS
    _, g0 = value_and_grad(jnp.asarray(center, dtype=jnp.float64))
    G = np.empty((dim, dim), dtype=np.float64)
    for j in range(dim):
        _, g_plus = value_and_grad(jnp.asarray(center + eps * probes[:, j], dtype=jnp.float64))
        # One-sided FD around the shared center gradient (2x cheaper than central).
        G[:, j] = (np.asarray(g_plus) - np.asarray(g0)) / eps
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
    """Jitted (mu, L, key, kappa) -> (samples, log_q). jet along every ray."""
    d = dim
    log_2pi = jnp.log(2.0 * jnp.pi)
    t_lo = jnp.asarray(_T_LO, dtype=jnp.float64)
    t_hi = jnp.asarray(_T_HI, dtype=jnp.float64)
    s2_min = jnp.asarray(_S2_MIN, dtype=jnp.float64)
    s2_max = jnp.asarray(_S2_MAX, dtype=jnp.float64)
    z_trunc = jnp.asarray(_Z_TRUNC, dtype=jnp.float64)
    log_surf = jnp.asarray(
        math.log(2.0) + 0.5 * d * math.log(math.pi) - float(jax.scipy.special.gammaln(0.5 * d)),
        dtype=jnp.float64,
    )
    log_w_wide = math.log(_WIDE_W)
    log_w_core = math.log(1.0 - _WIDE_W)
    wide_mult = jnp.asarray(_WIDE_MULT, dtype=jnp.float64)

    def ray_stage(mu, L, key, kappa):
        log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
        U = jax.random.normal(key, (_N_RAYS, d), dtype=jnp.float64)
        U = U / jnp.linalg.norm(U, axis=-1, keepdims=True)
        Vd = (L @ U.T).T

        def ray_fit(v):
            # Exact 1D Taylor data of g(r) = log_p(mu + r v) at radius r via jet.
            def ray_jet(r):
                def fun(rr):
                    return log_prob(mu + rr * v)

                lp, (g1, g2) = jet.jet(fun, (r,), ((jnp.asarray(1.0), jnp.asarray(0.0)),))
                return lp, g1, g2

            def newton_body(t, _):
                r = jnp.exp(t)
                _, g1, g2 = ray_jet(r)
                # h(t) = g(e^t) + d*t  (r^{d-1} Jacobian in log-radius)
                h1 = r * g1 + d
                h2 = r * g1 + (r**2) * g2
                h2_safe = jnp.where(h2 < -1e-8, h2, -1e-8)
                step = jnp.clip(-h1 / h2_safe, -1.0, 1.0)
                t_next = jnp.clip(t + step, t_lo, t_hi)
                return t_next, None

            t_init = 0.5 * jnp.log(jnp.asarray(d, dtype=jnp.float64))
            t_star, _ = jax.lax.scan(newton_body, t_init, None, length=_N_NEWTON)
            lp_star, g1s, g2s = ray_jet(jnp.exp(t_star))
            h2_star = jnp.exp(t_star) * g1s + (jnp.exp(t_star) ** 2) * g2s
            h2_safe = jnp.where(h2_star < -1e-8, h2_star, -1e-8)
            s2 = jnp.clip(-1.0 / h2_safe, s2_min, s2_max)
            log_z = lp_star + d * t_star + 0.5 * jnp.log(s2)
            return t_star, jnp.sqrt(s2), log_z

        _, fits = jax.lax.scan(lambda _, v: (None, ray_fit(v)), None, Vd)
        t_stars, s_s, log_zs = fits
        u = jax.random.normal(jax.random.fold_in(key, 4), (n_samples, d), dtype=jnp.float64)
        u = u / jnp.linalg.norm(u, axis=-1, keepdims=True)
        # Kernel-coupled per-sample component logits (mixture weights ~
        # exp(kappa u.u_k) * Z_k; temperature softens the Z influence).
        comp_logits = kappa * (u @ U.T) + _Z_TEMP * log_zs[None, :]  # (n, K)
        kidx = jax.random.categorical(jax.random.fold_in(key, 3), comp_logits, shape=(n_samples,))
        comp_pick = jax.random.uniform(jax.random.fold_in(key, 6), (n_samples,), dtype=jnp.float64)
        s_pick = s_s[kidx] * jnp.where(comp_pick < _WIDE_W, wide_mult, 1.0)

        # Exact truncated-normal draw per sample within its own component:
        # t restricted to the global window [t_lo, t_hi] (and +-Z_TRUNC sigma).
        u01 = jax.random.uniform(jax.random.fold_in(key, 5), (n_samples,), dtype=jnp.float64)
        z_lo = jnp.maximum((t_lo - t_stars[kidx]) / s_pick, -z_trunc)
        z_hi = jnp.minimum((t_hi - t_stars[kidx]) / s_pick, z_trunc)
        p_lo = jax.scipy.special.ndtr(z_lo)
        p_hi = jax.scipy.special.ndtr(z_hi)
        z_samp = jax.scipy.special.ndtri(p_lo + u01 * (p_hi - p_lo))
        t_samp = t_stars[kidx] + s_pick * z_samp
        r_samp = jnp.exp(t_samp)
        samples = mu[None, :] + r_samp[:, None] * (u @ L.T)

        def comp_logpdf(z_all_c, s_c):
            # z_all_c: (n, K) standardized offsets; s_c: (1, K) scale.
            log_norm = -0.5 * z_all_c**2 - jnp.log(s_c) - 0.5 * log_2pi
            p_lo_c = jax.scipy.special.ndtr(jnp.maximum((t_lo - t_stars) / s_c, -z_trunc))
            p_hi_c = jax.scipy.special.ndtr(jnp.minimum((t_hi - t_stars) / s_c, z_trunc))
            return log_norm - jnp.log(p_hi_c - p_lo_c)  # (n, K)

        z_all = (t_samp[:, None] - t_stars[None, :]) / s_s[None, :]
        core = comp_logpdf(z_all, s_s[None, :]) + log_w_core
        wid = comp_logpdf(z_all / wide_mult, s_s[None, :] * wide_mult) + log_w_wide
        # log q_polar(t, u) numerator/denominator (comp_logits already carry
        # the full per-component weight exp(kappa u.u_k) * Z_k^temp).
        num = jnp.stack([core, wid], axis=0) + comp_logits[None, :, :]
        den = comp_logits
        log_q = (
            jax.scipy.special.logsumexp(num, axis=(0, 2))
            - jax.scipy.special.logsumexp(den, axis=1)
            - log_surf
            - d * t_samp
            - log_det_L
        )
        return samples, log_q, U, t_stars, s_s, log_zs

    def radial_logq(theta, mu, L, U, t_stars, s_s, log_zs, kappa):
        """Exact radial-mixture log_q at arbitrary points (t, u recovered)."""
        log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
        y = jnp.linalg.solve(L, (theta - mu[None, :]).T).T  # (n, d) whitened offsets
        r_y = jnp.linalg.norm(y, axis=-1)
        t_pts = jnp.log(r_y)
        u_pts = y / r_y[:, None]
        comp_logits = kappa * (u_pts @ U.T) + _Z_TEMP * log_zs[None, :]  # (n, K)

        def comp_logpdf(z_all_c, s_c):
            log_norm = -0.5 * z_all_c**2 - jnp.log(s_c) - 0.5 * log_2pi
            p_lo_c = jax.scipy.special.ndtr(jnp.maximum((t_lo - t_stars) / s_c, -z_trunc))
            p_hi_c = jax.scipy.special.ndtr(jnp.minimum((t_hi - t_stars) / s_c, z_trunc))
            return log_norm - jnp.log(p_hi_c - p_lo_c)  # (n, K)

        z_all = (t_pts[:, None] - t_stars[None, :]) / s_s[None, :]
        core = comp_logpdf(z_all, s_s[None, :]) + log_w_core
        wid = comp_logpdf(z_all / wide_mult, s_s[None, :] * wide_mult) + log_w_wide
        num = jnp.stack([core, wid], axis=0) + comp_logits[None, :, :]
        den = comp_logits
        return (
            jax.scipy.special.logsumexp(num, axis=(0, 2))
            - jax.scipy.special.logsumexp(den, axis=1)
            - log_surf
            - d * t_pts
            - log_det_L
        )

    return jax.jit(ray_stage), jax.jit(radial_logq)


def _pilot_log_p(counted_target: CountedTarget, samples: np.ndarray) -> np.ndarray:
    """Honest, per-sample-counted target log_p at the pilot draws (scanned)."""
    f = lambda th: counted_target.log_prob(jnp.reshape(th, (samples.shape[1],)))
    return np.asarray(
        jax.lax.map(f, jnp.asarray(samples, dtype=jnp.float64)), dtype=np.float64
    )


def fit_and_sample(
    counted_target: CountedTarget,
    dim: int,
    n_samples: int = 1024,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a tractable radial proposal and return ``(samples, exact_log_q)``."""
    key = jax.random.PRNGKey(seed)
    ct = counted_target

    mu_map = _adam_map(ct.value_and_grad, dim)
    zero = np.zeros(dim, dtype=np.float64)
    candidates = [
        (zero, _dense_whitening(ct.value_and_grad, zero, dim)),
        (mu_map, _dense_whitening(ct.value_and_grad, mu_map, dim)),
    ]
    kappas = (0.0, max(dim / 4.0, 1.0), max(float(dim), 8.0))

    stage, _ = _make_ray_stage(ct.log_prob, dim, n_samples)

    def run_pilots(cands):
        best = None
        for mu, L in cands:
            for kap in kappas:
                samples, log_q, U, t_stars, s_s, log_zs = stage(
                    jnp.asarray(mu, dtype=jnp.float64),
                    L,
                    key,
                    jnp.asarray(kap, dtype=jnp.float64),
                )
                samples = np.asarray(samples, dtype=np.float64)
                log_q = np.asarray(log_q, dtype=np.float64)
                log_w = _pilot_log_p(ct, samples) - log_q
                w = np.exp(log_w - sp_logsumexp(log_w))
                ess = float(1.0 / np.sum(w**2))
                if best is None or ess > best[0]:
                    best = (ess, samples, log_q, w, mu, L, kap)
        return best

    ess, pilot_x, pilot_log_q, pilot_w, mu, L, kap = run_pilots(candidates)

    # Moment re-whitening: the importance weights estimate the target's
    # marginal coordinate scales; rescale L so the proposal spreads match
    # (fixes direction/scale inversions of purely local Laplace whitening),
    # then re-fit the rays under the adjusted whitening (up to 2 rounds).
    for _ in range(2):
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
        ess2, px2, pq2, pw2, mu2b, L2b, kap2 = run_pilots([(mu2, np.diag(ratios) @ L)])
        if ess2 > ess:
            ess, pilot_x, pilot_log_q, pilot_w, mu, L, kap = (
                ess2,
                px2,
                pq2,
                pw2,
                mu2b,
                L2b,
                kap2,
            )
        else:
            break

    return pilot_x, pilot_log_q
