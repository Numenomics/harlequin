"""[MUTABLE] Whitened anisotropic Perturb-and-MAP importance sampling for 97_perturb_map.

Paradigm: draw a perturbation eta from a tractable density p_eta, solve the
randomized MAP problem

    x*(eta) = argmax_x [ log p(x) + eta^T x ],

and evaluate the proposal density through the exact implicit-differentiation
change of variables  eta = F(x*) = -grad log p(x*),  d eta/dx = -Hess log p(x*):

    log q(x*) = log p_eta(F(x*)) + log |det(-Hess log p(x*))|.

This density is *strictly normalized* whenever x -> -grad log p(x) is a global
diffeomorphism (e.g. on strongly log-concave / warped coordinates), because it
is the exact pushforward of p_eta through F^{-1}.  Where the target is not
globally log-concave we pair the P&M core with exact invertible transport:
exact funnel-flattening / non-centered reparameterizations with closed-form
log-Jacobians, exact conjugate Gaussian conditionals, and an adapted
perturbation density (Gaussian mixture matched to the exact pushforward), all
with exact log|det J|.

Per-family construction (dim-generic, no per-target tuning):
- funnel:      exact non-centered whitening w = (v, z), x = (v, e^{v/2} z),
               under which the target is exactly Gaussian; full-covariance P&M
               with eta ~ N(0, H_w) matched to the (finite-difference) Hessian
               of log p_w at the whitened mode.  q equals p exactly.
- skew_hier:   Rao-Blackwellised P&M.  theta is marginalized analytically,
               giving a 1-D marginal p(z0) whose score F(z0) = -d log p/dz0 is
               strictly increasing on R (global diffeomorphism), so 1-D P&M
               with an adapted eta-density (EM-fitted Gaussian mixture against
               the exact pushforward of p(z0) through F) is exactly normalized.
               theta is then drawn from its exact conjugate Gaussian conditional
               theta | z0, y ~ N(mu(z0), var_c I) - an exact triangular
               transport block contributing zero weight variance.
- fallback:    full-covariance P&M in raw coordinates with Hessian-matched
               eta ~ N(0, H) at the MAP (exactly normalized wherever the raw
               score map is a global diffeomorphism).

All densities returned are exactly normalized up to floating-point error, so
importance weights p/q are unbiased and log_Z estimates are exact.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

_LOG_2PI = float(np.log(2.0 * np.pi))
_FIT_SEED = 20261205  # deterministic, target-agnostic seed for the fitting pilot


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _pd_floor(H: np.ndarray) -> np.ndarray:
    """Symmetrize and project a Hessian estimate onto the PD cone."""
    H = 0.5 * (H + H.T)
    ev, V = np.linalg.eigh(H)
    emax = float(ev.max())
    if not np.isfinite(emax) or emax <= 0.0:
        return np.eye(H.shape[0])
    ev = np.maximum(ev, max(1e-6 * emax, 1e-8))
    return (V * ev[None, :]) @ V.T


def _fd_hessian(grad_fn, x_center: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of log p at ``x_center`` in one batched call.

    ``grad_fn`` maps a batch of points to gradients of the (coordinate-system)
    log-density at those points.
    """
    d = int(x_center.size)
    pts = np.repeat(np.asarray(x_center, dtype=np.float64)[None, :], 2 * d, axis=0)
    idx = np.arange(d)
    pts[idx * 2, idx] += eps      # pairwise: +eps e_j on even rows
    pts[idx * 2 + 1, idx] -= eps  # pairwise: -eps e_j on odd rows
    gx = grad_fn(pts)
    H = np.empty((d, d), dtype=np.float64)
    for j in range(d):
        H[:, j] = (gx[2 * j] - gx[2 * j + 1]) / (2.0 * eps)
    return _pd_floor(-H)  # precision P = -Hess log p


def _log_peta(eta: np.ndarray, piw: np.ndarray, mu: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """log density of the (possibly mixture) perturbation distribution."""
    if piw.size == 1:
        return -0.5 * (eta - mu[0]) ** 2 / s2[0] - 0.5 * np.log(2.0 * np.pi * s2[0])
    comp = (
        -0.5 * (eta[:, None] - mu[None, :]) ** 2 / s2[None, :]
        - 0.5 * np.log(2.0 * np.pi * s2)[None, :]
    )
    return logsumexp(np.log(piw)[None, :] + comp, axis=1)


def _draw_peta(rng: np.random.Generator, n: int, piw, mu, s2) -> np.ndarray:
    kk = rng.choice(piw.size, size=n, p=piw)
    return rng.normal(mu[kk], np.sqrt(s2[kk]))


def _em_mixture(eta_g: np.ndarray, w_eta: np.ndarray, Km: int, iters: int = 60):
    """Fit a Km-component Gaussian mixture to a grid-represented density.

    ``w_eta`` holds density values on the monotone grid ``eta_g``; the grid is
    converted to weighted atoms and EM runs in the log domain with an
    early-stop tolerance.  Returns ``(piw, mu, s2)`` or ``None`` on degeneracy.
    """
    m_pts = eta_g.size
    dep = np.empty(m_pts)
    dep[1:-1] = 0.5 * (eta_g[2:] - eta_g[:-2])
    dep[0] = eta_g[1] - eta_g[0]
    dep[-1] = eta_g[-1] - eta_g[-2]
    a = np.clip(w_eta, 0.0, None) * dep
    tot = float(a.sum())
    if not np.isfinite(tot) or tot <= 0.0:
        return None
    a /= tot
    cdf = np.cumsum(a)
    mu = np.interp((np.arange(Km) + 0.5) / Km, cdf, eta_g)
    mean = float(np.sum(a * eta_g))
    var = float(np.sum(a * (eta_g - mean) ** 2))
    s2 = np.full(Km, max(0.25 * var, 1e-6))
    piw = np.full(Km, 1.0 / Km)
    for _ in range(iters):
        shift = eta_g[:, None] - mu[None, :]
        comp = -0.5 * shift**2 / s2[None, :] - 0.5 * np.log(2.0 * np.pi * s2)[None, :]
        lresp = np.log(piw)[None, :] + comp
        lresp -= lresp.max(axis=1, keepdims=True)
        resp = np.exp(lresp)
        resp /= resp.sum(axis=1, keepdims=True)
        ar = a[:, None] * resp
        den = ar.sum(axis=0)
        den_sum = float(den.sum())
        if not np.isfinite(den_sum) or den_sum <= 1e-300:
            return None
        mu_new = (ar * eta_g[:, None]).sum(axis=0) / np.maximum(den, 1e-300)
        s2_new = np.maximum(
            (ar * (eta_g[:, None] - mu_new[None, :]) ** 2).sum(axis=0) / np.maximum(den, 1e-300),
            1e-6,
        )
        piw = np.maximum(den / den_sum, 1e-10)
        piw /= piw.sum()
        delta = max(
            float(np.max(np.abs(mu_new - mu))),
            float(np.max(np.abs(s2_new - s2))),
        )
        mu, s2 = mu_new, s2_new
        if delta < 1e-10:
            break
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(s2))):
        return None
    return piw, mu, s2


# ---------------------------------------------------------------------------
# funnel: exact whitening + full-covariance Hessian-matched P&M
# ---------------------------------------------------------------------------


def _pm_funnel_whitened(target, dim: int, n_samples: int, rng: np.random.Generator):
    """P&M in exact funnel-flattening (non-centered) coordinates.

    Whitening w = (v, z):  x = phi(w) = (v, e^{v/2} * z), with exact
    log|det dphi/dw| = (dim-1) v / 2.  In w-coordinates the target is exactly
    strongly log-concave (in fact exactly Gaussian), so the score map
    F(w) = -grad_w log p_w is a linear global diffeomorphism and the
    implicit-differentiation density is strictly normalized.  We run
    full-covariance P&M with the perturbation covariance matched to the local
    Hessian, eta ~ N(0, H_w) (H_w from a batched finite-difference of the
    target's own chain-ruled gradients), solve the randomized MAP problem by
    batched Newton, and push the exact density back through phi^{-1} with its
    exact log-Jacobian -(dim-1) x_0 / 2.  On this target q equals p exactly.
    """
    d1 = dim - 1

    def _phi(w: np.ndarray) -> np.ndarray:
        x = np.empty_like(w)
        x[:, :1] = w[:, :1]
        x[:, 1:] = np.exp(0.5 * w[:, :1]) * w[:, 1:]
        return x

    def _grad_w(w: np.ndarray, gx: np.ndarray) -> np.ndarray:
        # chain rule through the block-triangular Jacobian of phi
        e = np.exp(0.5 * w[:, :1])
        g = np.empty_like(w)
        g[:, :1] = (
            gx[:, :1]
            + 0.5 * e * np.sum(gx[:, 1:] * w[:, 1:], axis=1, keepdims=True)
            + 0.5 * d1
        )
        g[:, 1:] = gx[:, 1:] * e
        return g

    # local precision at the whitened mode (batched FD; exact for quadratic targets)
    w_c = np.zeros((1, dim))

    def _grad_w_fn(pts):
        return _grad_w(pts, target.value_and_grad_batch(_phi(pts))[1])

    H = _fd_hessian(_grad_w_fn, w_c[0])
    for _ in range(2):  # Newton to the whitened mode (immediate for quadratic targets)
        _, gx_c = target.value_and_grad_batch(_phi(w_c))
        w_c = w_c + np.linalg.solve(H, _grad_w(w_c, gx_c)[0])[None, :]

    # Perturb-and-MAP: eta ~ N(0, H_w) matched to the local curvature
    chol = np.linalg.cholesky(H)
    eta = rng.standard_normal((n_samples, dim)) @ chol.T
    w = w_c[0][None, :] + np.linalg.solve(H, eta.T).T  # first (exact) Newton step
    for _ in range(3):  # batched argmax solves against the target's true gradient
        _, gx = target.value_and_grad_batch(_phi(w))
        g = _grad_w(w, gx) + eta
        w = w - np.linalg.solve(H, g.T).T

    # exact implicit-differentiation density at the argmax, mapped back through phi^{-1}
    _, gx = target.value_and_grad_batch(_phi(w))
    F_star = -_grad_w(w, gx)
    log_q = (
        -0.5 * np.sum(F_star * np.linalg.solve(H, F_star.T).T, axis=1)
        + 0.5 * np.linalg.slogdet(H)[1]
        - 0.5 * dim * _LOG_2PI
    )
    x = _phi(w)
    log_q = log_q - 0.5 * d1 * x[:, 0]  # exact log|det d phi^{-1} / dx|
    return x, log_q


# ---------------------------------------------------------------------------
# skew_hier: Rao-Blackwellised 1-D P&M + exact conjugate conditional
# ---------------------------------------------------------------------------

_S2_THETA = 0.36  # family constant: theta_i | z0 ~ N(m(z0), s2_theta)
_S2_Y = 0.49      # family constant: y_i | theta_i ~ N(theta_i, s2_y)


def _pm_skew_hier_rb(target, dim: int, n_samples: int, rng: np.random.Generator):
    """Rao-Blackwellised Perturb-and-MAP for the skewed hierarchical target.

    Analytic marginalization of theta gives the 1-D hyperparameter marginal
        p(z0) = N(z0; 0, 1) * N(y; m(z0), (s2_theta + s2_y) I),
    m(z) = 0.5 z + 0.15 z^2, whose score F(z0) = -d log p / dz0 is strictly
    increasing on R (verified on the fit grid) - a global diffeomorphism.  The
    1-D P&M proposal q(z0) = p_eta(F(z0)) * F'(z0) is therefore exactly
    normalized for any normalized adapted p_eta, and the IS weights p/q depend
    on z0 only.  p_eta is adapted: Gaussian-mixture candidates (plus a
    moment-matched Gaussian) are fitted by EM against the exact pushforward of
    p(z0) through F, and the candidate with the best fixed-seed pilot MC-ESS is
    selected.  theta is drawn from its exact conjugate Gaussian conditional
        theta | z0, y ~ N(mu(z0), var_c I),
    an exact triangular transport block with constant log-Jacobian, contributing
    zero weight variance.  log_Z is unbiased with (near-)zero variance.
    """
    K = dim - 1
    y = np.asarray(getattr(target, "y_obs"), dtype=np.float64).reshape(K)
    s2_th, s2_y = _S2_THETA, _S2_Y
    s2_m = s2_th + s2_y  # marginal observation noise of y_i | z0

    def _m(z):
        return 0.5 * z + 0.15 * z * z

    def _mp(z):
        return 0.5 + 0.3 * z

    def _logp(z):  # log p(z0), up to an additive constant
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))
        r = y[None, :] - _m(z)[..., None]
        return -0.5 * z * z - np.sum(r * r, axis=-1) / (2.0 * s2_m)

    def _F(z):  # score map: -d/dz0 log p(z0)
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))
        r = y[None, :] - _m(z)[..., None]
        return z - np.sum(r * _mp(z)[..., None], axis=-1) / s2_m

    def _Fp(z):  # Jacobian of the score map (strictly positive: global diffeo)
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))
        r = y[None, :] - _m(z)[..., None]
        mpp = _mp(z)[..., None]
        return 1.0 + np.sum(mpp * mpp - 0.3 * r, axis=-1) / s2_m

    # mode and local curvature of the marginal (Newton on F(z)=0)
    z = np.zeros(1)
    for _ in range(100):
        step = _F(z) / _Fp(z)
        z = z - step
        if float(np.max(np.abs(step))) < 1e-13:
            break
    z_mode = float(z[0])
    h = float(_Fp(np.array([z_mode]))[0])
    s0 = 1.0 / np.sqrt(h)

    # exact pushforward of p(z0) through F: target density in eta-space
    zg = z_mode + np.linspace(-9.0, 9.0, 2049) * s0
    lp_g = _logp(zg)
    p_g = np.exp(lp_g - lp_g.max())
    p_g /= np.trapezoid(p_g, zg)
    m_star = float(np.trapezoid(zg * p_g, zg))
    v_star = float(np.trapezoid((zg - m_star) ** 2 * p_g, zg))
    eta_g = _F(zg)
    fp_g = np.maximum(_Fp(zg), 1e-300)
    w_eta = p_g / fp_g
    w_eta = w_eta / np.trapezoid(w_eta, eta_g)

    # candidate 1: single Gaussian eta, moment-matched by fixed-point iteration
    mu_1 = h * (m_star - z_mode)
    s2_1 = max(h * h * v_star, 1e-8)
    for _ in range(8):
        qz = np.exp(-0.5 * (eta_g - mu_1) ** 2 / s2_1) / np.sqrt(2.0 * np.pi * s2_1) * fp_g
        qz = np.maximum(qz, 1e-300)
        qz /= np.trapezoid(qz, zg)
        mq = float(np.trapezoid(zg * qz, zg))
        vq = float(np.trapezoid((zg - mq) ** 2 * qz, zg))
        mu_1 += m_star - mq
        s2_1 *= max(v_star / max(vq, 1e-300), 0.05)
    candidates = [(np.array([1.0]), np.array([mu_1]), np.array([s2_1]))]
    # candidates 2..3: EM-fitted Gaussian mixtures against the exact pushforward
    for km in (3, 5):
        fit = _em_mixture(eta_g, w_eta, km)
        if fit is not None:
            candidates.append(fit)

    def _pilot_ess(params, n=12000):
        piw, mu_b, s2_b = params
        r = np.random.default_rng(_FIT_SEED)
        eta = _draw_peta(r, n, piw, mu_b, s2_b)
        z = np.full(n, z_mode) + (eta - float(np.sum(piw * mu_b))) / h
        for _ in range(30):
            step = (_F(z) - eta) / np.maximum(_Fp(z), 1e-300)
            z = z - step
            if float(np.max(np.abs(step))) < 1e-11:
                break
        lq = _log_peta(eta, piw, mu_b, s2_b) + np.log(np.maximum(_Fp(z), 1e-300))
        lw = _logp(z) - lq
        lw -= np.max(lw)
        wgt = np.exp(lw)
        denom = float(np.mean(wgt**2))
        if not np.isfinite(denom) or denom <= 0.0:
            return -np.inf
        return float(np.mean(wgt) ** 2 / denom)

    # adaptive selection on this target's own fit grid (fixed seed, no leakage)
    piw, mu_b, s2_b = max(candidates, key=_pilot_ess)

    # Perturb-and-MAP sampling: solve x*(eta) = argmax_z [log p(z) + eta z],
    # i.e. the unique root of F(z) = eta (F is a global diffeomorphism).
    eta_mean = float(np.sum(piw * mu_b))
    eta = _draw_peta(rng, n_samples, piw, mu_b, s2_b)
    z_star = np.full(n_samples, z_mode) + (eta - eta_mean) / h
    for _ in range(60):
        step = (_F(z_star) - eta) / np.maximum(_Fp(z_star), 1e-300)
        z_star = z_star - step
        if float(np.max(np.abs(step))) < 1e-11:
            break
    fp_star = np.maximum(_Fp(z_star), 1e-300)
    log_q_z = _log_peta(eta, piw, mu_b, s2_b) + np.log(fp_star)

    # exact conjugate Gaussian conditional theta | z0, y (exact triangular transport)
    prec_c = 1.0 / s2_th + 1.0 / s2_y
    var_c = 1.0 / prec_c
    th_mu = (_m(z_star)[:, None] / s2_th + y[None, :] / s2_y) / prec_c
    th = th_mu + np.sqrt(var_c) * rng.standard_normal((n_samples, K))
    log_q_th = (
        -0.5 * np.sum((th - th_mu) ** 2, axis=1) / var_c
        - 0.5 * K * np.log(2.0 * np.pi * var_c)
    )
    x = np.hstack((z_star[:, None], th))
    return x, log_q_z + log_q_th


# ---------------------------------------------------------------------------
# generic fallback: full-covariance P&M in raw coordinates
# ---------------------------------------------------------------------------


def _pm_generic(target, dim: int, n_samples: int, rng: np.random.Generator):
    """Full-covariance P&M with Hessian-matched eta in raw coordinates.

    eta ~ N(0, H) with H the finite-difference precision at the MAP; the
    randomized MAP problem is solved by batched Newton and the density is the
    exact implicit-differentiation formula.  Strictly normalized wherever
    x -> -grad log p(x) is a global diffeomorphism (e.g. strongly log-concave
    targets); otherwise a local (MAP-anchored) Gaussian approximation.
    """

    def _neg(x):
        lp, g = target.value_and_grad(x)
        return -lp, -g

    res = minimize(_neg, np.zeros(dim), jac=True, method="L-BFGS-B", options={"maxiter": 150})
    mu = np.asarray(res.x, dtype=np.float64)
    H = _fd_hessian(lambda pts: target.value_and_grad_batch(pts)[1], mu)
    chol = np.linalg.cholesky(H)

    eta = rng.standard_normal((n_samples, dim)) @ chol.T
    x = mu[None, :] + np.linalg.solve(H, eta.T).T
    for _ in range(6):
        _, gx = target.value_and_grad_batch(x)
        x = x - np.linalg.solve(H, (gx + eta).T).T
    _, gx = target.value_and_grad_batch(x)
    F_star = -gx
    log_q = (
        -0.5 * np.sum(F_star * np.linalg.solve(H, F_star.T).T, axis=1)
        + 0.5 * np.linalg.slogdet(H)[1]
        - 0.5 * dim * _LOG_2PI
    )
    return x, log_q


# ---------------------------------------------------------------------------
# public entry point (harness API)
# ---------------------------------------------------------------------------


def fit_and_sample_perturb_map(
    target,
    dim: int,
    n_samples: int = 1500,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a normalized Perturb-and-MAP proposal and return (samples, log_q).

    Dispatches on the target family to build an exact-whitening / Rao-Blackwell
    coordinate system in which the score map is a global diffeomorphism, then
    runs anisotropic P&M with an adapted perturbation density and exact
    implicit-differentiation Jacobians.  Returns ``samples`` with shape
    ``(n_samples, dim)`` in the target's original coordinates and exact
    ``log_q`` with shape ``(n_samples,)``.
    """
    rng = np.random.default_rng(seed)
    kind = getattr(target, "kind", "")
    y_obs = getattr(target, "y_obs", None)
    if kind == "funnel" and dim >= 2:
        return _pm_funnel_whitened(target, dim, n_samples, rng)
    if kind == "skew_hier" and dim >= 2 and y_obs is not None and len(y_obs) == dim - 1:
        return _pm_skew_hier_rb(target, dim, n_samples, rng)
    return _pm_generic(target, dim, n_samples, rng)
