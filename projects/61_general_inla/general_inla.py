"""Nested Laplace approximation (INLA) for Project 61.

Paradigm: split the parameter vector into a small set of *hyperparameters*
``theta`` (``k = 2`` coordinates, chosen as the directions of largest posterior
variance) and a high-dimensional *latent field* ``x``.  The latent field is
integrated out with an inner conditional Laplace approximation, while the
hyperparameters are integrated with Gauss-Hermite product quadrature over the
*marginal* posterior ``p(theta | y)``:

    p(theta | y) ~ exp(g(theta)),   g(theta) = f(theta, x*(theta))
                                              - 0.5 log|H_LL(theta)|

where ``x*(theta)`` is the conditional mode and ``H_LL`` the conditional
Hessian.  The mode of ``g`` (not the joint mode) is located first, so the
quadrature proposal is centred in the right place: this is what repairs the
classic funnel/volume-term failure of a global joint Laplace fit.

Marginal distributions are obtained as weighted mixtures of the conditional
Laplace Gaussians.  A third-order (skew) correction is added per latent
coordinate from the third derivative of the conditional log-density, and
quantiles are produced with a Cornish-Fisher (third/fourth-moment) expansion
(for hyperparameters) or by exact inversion of the Gaussian-mixture CDF (for
latent coordinates).

Only ``target.log_prob`` / ``target.value_and_grad`` are used, so the method is
a black-box, target-agnostic nested Laplace scheme.
"""

from __future__ import annotations

import os as _os

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

import jax.numpy as jnp

# --------------------------------------------------------------------------- #
# Small numerical helpers
# --------------------------------------------------------------------------- #

_DEBUG = bool(_os.environ.get("INLA_DEBUG"))


def _count(target) -> int:
    return int(getattr(target, "total_calls", 0))


def _mark(target, label: str) -> None:
    if _DEBUG:
        print(f"  [evals] {label}: {_count(target)}", flush=True)

_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_LOG_2PI = float(np.log(2.0 * np.pi))
# Gauss-Hermite order per hyperparameter dimension and inflation of the
# marginal Laplace covariance (heavy-tailed marginals have a larger spread
# than their curvature at the mode suggests).
_N_QUAD = 7
_INFLATE = 1.6
# Refinement (pilot) pass: proposal covariance multiplier applied to the
# pilot importance-weighted covariance.
_REFINE_INFLATE = 1.4
_Z_TABLE = {"q05": -1.6448536269514722, "q95": 1.6448536269514722}


def _gh(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes/weights for weight exp(-x^2)."""
    if n not in _GH_CACHE:
        x, w = np.polynomial.hermite.hermgauss(n)
        _GH_CACHE[n] = (np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64))
    return _GH_CACHE[n]


def _inv_spd(a: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Symmetric positive-definite inverse with an eigenvalue floor."""
    a = 0.5 * (a + a.T)
    evals, evecs = np.linalg.eigh(a)
    evals = np.maximum(evals, floor)
    return (evecs / evals[None, :]) @ evecs.T


def _logdet_spd(a: np.ndarray, floor: float = 1e-10) -> tuple[np.ndarray, float]:
    """Return (regularised matrix, log-determinant) for a symmetric matrix."""
    a = 0.5 * (a + a.T)
    evals, evecs = np.linalg.eigh(a)
    evals = np.maximum(evals, floor)
    return (evecs * evals[None, :]) @ evecs.T, float(np.sum(np.log(evals)))


def _remaining_budget(target) -> int | None:
    cap = getattr(target, "max_evals", None)
    used = getattr(target, "total_calls", None)
    if cap is None or used is None:
        return None
    return int(cap) - int(used)


def _choose_nquad(target, per_node: int, k: int, default: int, reserve: int = 60) -> int:
    """Largest Gauss-Hermite order that fits the remaining evaluation budget."""
    rem = _remaining_budget(target)
    if rem is None:
        return default
    avail = rem - reserve
    n = default
    while n > 2 and (n**k) * per_node > avail:
        n -= 1
    return max(n, 2)


def _softmax(logw: np.ndarray) -> np.ndarray:
    w = np.exp(logw - np.max(logw))
    return w / np.sum(w)


class _Problem:
    """Thin wrapper around a metered black-box log-density."""

    def __init__(self, target, dim: int) -> None:
        self.target = target
        self.dim = int(dim)

    def value_and_grad(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = self.target.value_and_grad(jnp.asarray(z, dtype=jnp.float64))
        return float(lp), np.asarray(grad, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Hessians by finite differences of the gradient (honest call accounting)
# --------------------------------------------------------------------------- #


def _full_hessian(prob: _Problem, z: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of ``-log p`` at ``z`` (``dim`` grad calls)."""
    d = prob.dim
    _, g0 = prob.value_and_grad(z)
    hess = np.empty((d, d), dtype=np.float64)
    for j in range(d):
        e = np.zeros(d, dtype=np.float64)
        e[j] = eps
        _, gp = prob.value_and_grad(z + e)
        _, gm = prob.value_and_grad(z - e)
        hess[:, j] = -(gp - gm) / (2.0 * eps)
    return 0.5 * (hess + hess.T)


def _block_hessian(
    prob: _Problem,
    z: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    g_cols: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Hessian block ``-(d grad / d z)[rows, cols]`` via forward differences.

    ``g_cols`` is the gradient restricted to ``cols`` at ``z`` (already known),
    so only ``len(cols)`` extra gradient evaluations are needed.
    """
    d = prob.dim
    m = len(cols)
    out = np.empty((len(rows), m), dtype=np.float64)
    for jj, j in enumerate(cols):
        e = np.zeros(d, dtype=np.float64)
        e[j] = eps
        _, gp = prob.value_and_grad(z + e)
        out[:, jj] = -(gp[rows] - g_cols) / eps
    return 0.5 * (out + out.T) if out.shape[0] == out.shape[1] else out


# --------------------------------------------------------------------------- #
# Core nested Laplace machinery
# --------------------------------------------------------------------------- #


class _NestedLaplace:
    def __init__(self, prob: _Problem, hidx: np.ndarray, lidx: np.ndarray) -> None:
        self.prob = prob
        self.hidx = np.asarray(hidx, dtype=np.int64)
        self.lidx = np.asarray(lidx, dtype=np.int64)
        self.k = len(self.hidx)
        self.m = len(self.lidx)
        self.dim = prob.dim

    # -- layout helpers ---------------------------------------------------- #
    def _assemble(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        z = np.empty(self.dim, dtype=np.float64)
        z[self.hidx] = theta
        z[self.lidx] = x
        return z

    # -- inner conditional mode ------------------------------------------- #
    def _cond_mode(
        self,
        theta: np.ndarray,
        x0: np.ndarray,
        maxiter: int = 20,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        lidx = self.lidx

        def obj(x: np.ndarray):
            lp, grad = self.prob.value_and_grad(self._assemble(theta, x))
            return -lp, -grad[lidx]

        x = np.asarray(x0, dtype=np.float64)
        fval, g_l = np.inf, np.full(self.m, np.nan)
        for start in (x, np.zeros(self.m, dtype=np.float64)):
            res = minimize(
                obj,
                start,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": maxiter, "ftol": 1e-8, "gtol": 1e-6},
            )
            cand = np.asarray(res.x, dtype=np.float64)
            cf, cg = -float(res.fun), -np.asarray(res.jac, dtype=np.float64)
            if np.all(np.isfinite(cand)) and np.isfinite(cf) and np.all(np.isfinite(cg)):
                return cand, cf, cg
        return x, fval, g_l

    # -- integrated log-posterior g(theta) -------------------------------- #
    def g_eval(
        self,
        theta: np.ndarray,
        x_warm: np.ndarray,
        want_full_hessian: bool = False,
        maxiter: int = 20,
    ) -> dict:
        x, fval, g_l = self._cond_mode(theta, x_warm, maxiter=maxiter)
        z = self._assemble(theta, x)

        def _bad() -> dict:
            xm = np.zeros(self.m, dtype=np.float64)
            return {
                "theta": np.asarray(theta, dtype=np.float64),
                "x": xm,
                "z": self._assemble(theta, xm),
                "f": -1e30,
                "g": -1e30,
                "hess_ll": np.eye(self.m),
                "logdet": 0.0,
                "g_l": np.zeros(self.m),
                "ok": False,
            }

        if not (np.all(np.isfinite(x)) and np.isfinite(fval)):
            return _bad()
        hess_ll = _block_hessian(self.prob, z, self.lidx, self.lidx, g_l)
        if not np.all(np.isfinite(hess_ll)):
            return _bad()
        try:
            hess_ll, logdet = _logdet_spd(hess_ll)
        except np.linalg.LinAlgError:
            return _bad()
        gval = fval - 0.5 * logdet
        if not np.isfinite(gval):
            return _bad()
        out = {
            "theta": np.asarray(theta, dtype=np.float64),
            "x": x,
            "z": z,
            "f": fval,
            "g": gval,
            "hess_ll": hess_ll,
            "logdet": logdet,
            "g_l": g_l,
            "ok": True,
        }
        if want_full_hessian:
            out["hess"] = _full_hessian(self.prob, z)
        return out


# --------------------------------------------------------------------------- #
# Quantile constructions
# --------------------------------------------------------------------------- #


def _cornish_fisher(mean: float, var: float, m3: float, m4: float, z: float) -> float:
    """Cornish-Fisher quantile from mean/variance/third/fourth central moments."""
    var = max(float(var), 1e-12)
    sd = np.sqrt(var)
    skew = m3 / (sd**3)
    exkurt = m4 / (var * var) - 3.0
    skew = float(np.clip(skew, -1.8, 1.8))
    exkurt = float(np.clip(exkurt, -1.5, 8.0))
    zz = z + (skew / 6.0) * (z * z - 1.0)
    zz += (exkurt / 24.0) * (z**3 - 3.0 * z)
    zz -= (skew * skew / 36.0) * (2.0 * z**3 - 5.0 * z)
    return float(mean + sd * zz)


def _mixture_quantiles(
    comp_means: np.ndarray,
    comp_vars: np.ndarray,
    weights: np.ndarray,
    probs: np.ndarray,
    n_grid: int = 4001,
) -> np.ndarray:
    """Exact quantiles of a weighted Gaussian mixture by CDF inversion."""
    comp_means = np.asarray(comp_means, dtype=np.float64).ravel()
    comp_vars = np.maximum(np.asarray(comp_vars, dtype=np.float64).ravel(), 1e-12)
    w = np.asarray(weights, dtype=np.float64).ravel()
    w = w / np.sum(w)
    sd = np.sqrt(comp_vars)
    mean = float(np.sum(w * comp_means))
    var = float(np.sum(w * (comp_vars + (comp_means - mean) ** 2)))
    sd_all = max(np.sqrt(max(var, 1e-12)), 1e-9)

    lo = float(np.min(comp_means - 7.0 * sd))
    hi = float(np.max(comp_means + 7.0 * sd))
    lo = min(lo, mean - 9.0 * sd_all)
    hi = max(hi, mean + 9.0 * sd_all)
    grid = np.linspace(lo, hi, n_grid)
    # CDF of mixture: sum_q w_q Phi((x - m_q)/s_q)
    cdf = np.zeros_like(grid)
    for m, s, wq in zip(comp_means, sd, w):
        if wq <= 0.0:
            continue
        cdf += wq * ndtr((grid - m) / s)
    cdf = np.clip(cdf, 0.0, 1.0)
    cdf = np.maximum.accumulate(cdf)
    qs = np.interp(probs, cdf, grid)
    # Guard against flat tails.
    qs = np.where(np.isfinite(qs), qs, mean)
    return np.asarray(qs, dtype=np.float64)


def _third_derivative(
    prob: _Problem,
    z: np.ndarray,
    lidx: np.ndarray,
    g_l: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Third derivative of the log-density along each latent coordinate.

    ``t_i = d^3 f / d x_i^3`` computed by a central second difference of the
    gradient component ``g_i`` with the centre value already known.
    """
    d = prob.dim
    m = len(lidx)
    t = np.empty(m, dtype=np.float64)
    for jj, j in enumerate(lidx):
        e = np.zeros(d, dtype=np.float64)
        e[j] = eps
        _, gp = prob.value_and_grad(z + e)
        _, gm = prob.value_and_grad(z - e)
        t[jj] = (gp[j] - 2.0 * g_l[jj] + gm[j]) / (eps * eps)
    return t


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def fit_general_inla(target, seed: int = 0) -> dict[str, np.ndarray]:
    """Nested Laplace (INLA) marginal estimates: mean, var, q05, q95."""
    dim = int(target.dim)
    prob = _Problem(target, dim)
    k = 2 if dim >= 5 else max(1, dim - 1)

    # ------------------------------------------------------------------ #
    # 1. Joint MAP (only used to seed the marginal-mode search).
    # ------------------------------------------------------------------ #
    def joint_obj(z: np.ndarray):
        lp, grad = prob.value_and_grad(z)
        return -lp, -grad

    res = minimize(
        joint_obj,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-8},
    )
    z_map = np.asarray(res.x, dtype=np.float64)
    _mark(prob.target, "joint MAP")

    # ------------------------------------------------------------------ #
    # 2. Select hyperparameters: coordinates with the largest Laplace
    #    marginal variance (the weakly identified directions).
    # ------------------------------------------------------------------ #
    hess_map = _full_hessian(prob, z_map, eps=1e-4)
    cov_map = _inv_spd(hess_map)
    hidx = np.sort(np.argsort(np.diag(cov_map))[::-1][:k])
    lidx = np.array([i for i in range(dim) if i not in set(hidx.tolist())], dtype=np.int64)
    nl = _NestedLaplace(prob, hidx, lidx)

    hh = hess_map[np.ix_(hidx, hidx)]
    hl = hess_map[np.ix_(hidx, lidx)]
    ll = hess_map[np.ix_(lidx, lidx)]
    schur = hh - hl @ _inv_spd(ll) @ hl.T
    sigma0 = _inv_spd(schur)
    _mark(prob.target, "hyper selection Hessian")

    # ------------------------------------------------------------------ #
    # 3. Locate the mode of the *marginal* log-posterior g(theta).
    #    Warm starts are threaded through a mutable cache.
    # ------------------------------------------------------------------ #
    state = {"x": z_map[lidx].copy(), "cache": {}}

    def g_only(theta: np.ndarray, maxiter: int = 8) -> float:
        theta = np.asarray(theta, dtype=np.float64)
        key = tuple(np.round(theta, 9))
        if key in state["cache"]:
            return state["cache"][key]["g"]
        rec = nl.g_eval(theta, state["x"], maxiter=maxiter)
        if rec["ok"]:
            state["x"] = rec["x"]
        state["cache"][key] = rec
        val = rec["g"]
        return val if np.isfinite(val) else -1e30

    theta_cur = z_map[hidx].copy()
    x_cur = z_map[lidx].copy()
    rec = nl.g_eval(theta_cur, x_cur)
    state["cache"][tuple(np.round(theta_cur, 9))] = rec
    state["x"] = rec["x"]

    fd_step = 0.02

    def marginal_obj(theta: np.ndarray):
        theta = np.asarray(theta, dtype=np.float64)
        f0 = g_only(theta)
        grad = np.empty(k, dtype=np.float64)
        for j in range(k):
            e = np.zeros(k, dtype=np.float64)
            e[j] = fd_step
            fp = g_only(theta + e)
            grad[j] = (fp - f0) / fd_step
        # g is the log marginal density: maximise it, i.e. minimise -g.
        return -f0, -grad

    sd0 = np.sqrt(np.maximum(np.diag(sigma0), 1e-12))
    bounds = [
        (theta_cur[j] - 8.0 * sd0[j], theta_cur[j] + 8.0 * sd0[j]) for j in range(k)
    ]
    opt = minimize(
        marginal_obj,
        theta_cur,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 14, "ftol": 1e-7, "gtol": 1e-4},
    )
    theta_mode = np.asarray(opt.x, dtype=np.float64)
    _mark(prob.target, "marginal-mode search")

    # ------------------------------------------------------------------ #
    # 4. Marginal covariance at the mode and a Gauss-Hermite product grid.
    # ------------------------------------------------------------------ #
    rec_mode = nl.g_eval(theta_mode, state["x"], want_full_hessian=True, maxiter=40)
    if not rec_mode.get("ok", True) or "hess" not in rec_mode:
        theta_mode = z_map[hidx].copy()
        rec_mode = nl.g_eval(theta_mode, z_map[lidx].copy(), want_full_hessian=True, maxiter=40)
    if not rec_mode.get("ok", True) or "hess" not in rec_mode:
        rec_mode["hess"] = hess_map
    hess_mode = rec_mode["hess"]
    _mark(prob.target, "mode Hessian")

    # Marginal Laplace covariance: numerical Hessian of the integrated
    # log-posterior g(theta) at its mode.  Unlike the joint Schur complement
    # this retains the curvature of the -0.5 log|H_LL| volume term.
    schur_m = hess_mode[np.ix_(hidx, hidx)] - hess_mode[np.ix_(hidx, lidx)] @ (
        _inv_spd(hess_mode[np.ix_(lidx, lidx)])
    ) @ hess_mode[np.ix_(hidx, lidx)].T
    sigma_schur = _inv_spd(schur_m)
    steps = np.maximum(0.15 * np.sqrt(np.maximum(np.diag(sigma_schur), 1e-8)), 0.05)

    def _g_hessian() -> np.ndarray:
        kk = k
        f0 = g_only(theta_mode)
        hess_g = np.zeros((kk, kk), dtype=np.float64)
        base = [g_only(theta_mode + steps[i] * np.eye(kk)[i]) for i in range(kk)]
        neg = [g_only(theta_mode - steps[i] * np.eye(kk)[i]) for i in range(kk)]
        for i in range(kk):
            hess_g[i, i] = (base[i] - 2.0 * f0 + neg[i]) / steps[i] ** 2
        for i in range(kk):
            for j in range(i + 1, kk):
                ei = steps[i] * np.eye(kk)[i]
                ej = steps[j] * np.eye(kk)[j]
                fpp = g_only(theta_mode + ei + ej)
                fpm = g_only(theta_mode + ei - ej)
                fmp = g_only(theta_mode - ei + ej)
                fmm = g_only(theta_mode - ei - ej)
                hess_g[i, j] = hess_g[j, i] = (fpp - fpm - fmp + fmm) / (
                    4.0 * steps[i] * steps[j]
                )
        return 0.5 * (hess_g + hess_g.T)

    try:
        hess_g = _g_hessian()
        neg_evals = np.linalg.eigvalsh(-hess_g)
        if np.all(np.isfinite(neg_evals)) and np.min(neg_evals) > 0.0:
            sigma = _inv_spd(-hess_g) * _INFLATE
        else:
            sigma = sigma_schur * _INFLATE
    except Exception:
        sigma = sigma_schur * _INFLATE
    # Guard against wild estimates: cap the diagonal at 5x the Schur estimate.
    cap = 5.0 * np.diag(sigma_schur)
    d_sig = np.minimum(np.diag(sigma), cap)
    sigma = sigma.copy()
    np.fill_diagonal(sigma, d_sig)
    sigma = 0.5 * (sigma + sigma.T)
    sigma = _inv_spd(_inv_spd(sigma))  # keep symmetric PD
    _mark(prob.target, "marginal g Hessian")

    per_node = nl.m + 14
    kk = k

    def _eval_grid(center, cov, nq, x_start):
        """Evaluate the integrated posterior on a Gauss-Hermite product grid.

        Returns the weighted theta nodes, the inner-Laplace records and the
        self-normalised weights.
        """
        chol_q = np.linalg.cholesky(cov)
        nodes_q, wts_q = _gh(nq)
        logw_q = np.log(wts_q)
        g1 = np.stack(np.meshgrid(*([nodes_q] * kk), indexing="ij"), axis=-1).reshape(-1, kk)
        lw1 = np.stack(np.meshgrid(*([logw_q] * kk), indexing="ij"), axis=-1).reshape(-1, kk)
        log_quad_w = np.sum(lw1, axis=1)
        th = center[None, :] + np.sqrt(2.0) * (g1 @ chol_q.T)

        # Greedy nearest-neighbour path for warm-starting the inner solves.
        order: list[int] = []
        remaining = list(range(len(g1)))
        cur = np.zeros(kk, dtype=np.float64)
        for _ in range(len(g1)):
            dist = np.linalg.norm(g1[remaining] - cur[None, :], axis=1)
            pick = int(np.argmin(dist))
            idx = remaining.pop(pick)
            order.append(idx)
            cur = g1[idx]
        order_arr = np.asarray(order, dtype=np.int64)
        th = th[order_arr]
        log_quad_w = log_quad_w[order_arr]

        recs: list[dict] = []
        xw = np.asarray(x_start, dtype=np.float64)
        for tq in th:
            r = nl.g_eval(tq, xw, maxiter=30)
            xw = r["x"]
            recs.append(r)

        f_vals = np.array([r["f"] for r in recs])
        logdets = np.array([r["logdet"] for r in recs])
        g_vals = f_vals - 0.5 * logdets
        diff = th - center[None, :]
        quad = np.einsum("qi,qi->q", diff @ np.linalg.inv(cov), diff)
        log_prop = (
            -0.5 * kk * _LOG_2PI
            - 0.5 * float(np.linalg.slogdet(cov)[1])
            - 0.5 * quad
        )
        wq = _softmax(log_quad_w + g_vals - log_prop)
        return th, recs, wq

    def _wmean_cov(th, wq):
        m_ = wq @ th
        c_ = (th - m_).T @ (wq[:, None] * (th - m_))
        return m_, 0.5 * (c_ + c_.T)

    rem = _remaining_budget(prob.target)
    nq_pilot = 5 if dim <= 40 else 4
    nq_final = _N_QUAD if dim <= 40 else max(3, _N_QUAD - 2)
    if rem is not None:
        nq_final = _choose_nquad(
            prob.target,
            per_node,
            kk,
            nq_final,
            reserve=nq_pilot**kk * per_node + 2 * nl.m + 40,
        )

    if nq_final <= nq_pilot:
        # Not enough budget for a pilot + refined pass: single pass.
        thetas, records, w = _eval_grid(theta_mode, sigma, nq_final, rec_mode["x"])
    else:
        # (a) cheap pilot pass to learn the (diagonal-dominated) target spread;
        th_p, rec_p, w_p = _eval_grid(theta_mode, sigma, nq_pilot, rec_mode["x"])
        mean_p, cov_p = _wmean_cov(th_p, w_p)
        sigma2 = cov_p * _REFINE_INFLATE
        # Regularise: keep it PD and bounded relative to the pilot proposal.
        floor = 0.15 * np.diag(sigma)
        cap2 = 8.0 * np.diag(sigma)
        d2 = np.clip(np.diag(sigma2), floor, cap2)
        sigma2 = 0.5 * (sigma2 + sigma2.T)
        np.fill_diagonal(sigma2, d2)
        try:
            np.linalg.cholesky(sigma2)
            sigma2 = _inv_spd(_inv_spd(sigma2))
            ok2 = True
        except np.linalg.LinAlgError:
            ok2 = False
        if ok2 and np.all(np.isfinite(mean_p)):
            # (b) high-order final pass at the refined proposal.
            thetas, records, w = _eval_grid(mean_p, sigma2, nq_final, rec_mode["x"])
        else:
            thetas, records, w = th_p, rec_p, w_p

    _mark(prob.target, "quadrature grid")
    if _DEBUG:
        th_mean = w @ thetas
        th_cov = (thetas - th_mean).T @ (w[:, None] * (thetas - th_mean))
        th_skew = w @ ((thetas - th_mean) / np.sqrt(np.diag(th_cov))) ** 3
        print(f"  [theta] wmean={np.round(th_mean, 4)} wvar_diag={np.round(np.diag(th_cov), 4)} wskew={np.round(th_skew, 3)}")

    # ------------------------------------------------------------------ #
    # 6. Moments and quantiles for every coordinate.
    # ------------------------------------------------------------------ #
    # Precompute conditional latent variances and skew terms.
    cond_vars = np.empty((len(records), nl.m), dtype=np.float64)
    for qi, r in enumerate(records):
        if not r.get("ok", True):
            cond_vars[qi] = 1e-8
            continue
        cond_vars[qi] = np.diag(_inv_spd(r["hess_ll"]))

    # Third-order skewness of each conditional latent marginal, evaluated once
    # at the marginal mode.  The skewness gamma_i = t_i * sigma_i^3 is close to
    # constant across quadrature nodes, so it is reused there.
    skew_gamma = np.zeros(nl.m, dtype=np.float64)
    rem = _remaining_budget(prob.target)
    if rec_mode.get("ok", True) and (rem is None or rem > 2 * nl.m + 10):
        t_mode = _third_derivative(prob, rec_mode["z"], nl.lidx, rec_mode["g_l"])
        v_mode = np.diag(_inv_spd(rec_mode["hess_ll"]))
        skew_gamma = t_mode * v_mode ** 3
    _mark(prob.target, "third derivatives")
    cond_skew = np.tile(skew_gamma[None, :], (len(records), 1))

    mean = np.empty(dim, dtype=np.float64)
    var = np.empty(dim, dtype=np.float64)
    m3 = np.empty(dim, dtype=np.float64)
    m4 = np.empty(dim, dtype=np.float64)
    q05 = np.empty(dim, dtype=np.float64)
    q95 = np.empty(dim, dtype=np.float64)

    hyper_pos = {int(h): p for p, h in enumerate(hidx)}
    latent_pos = {int(l): p for p, l in enumerate(lidx)}

    for j in range(dim):
        if j in hyper_pos:
            p = hyper_pos[j]
            cm = thetas[:, p]
            mu = float(np.sum(w * cm))
            dv = cm - mu
            mean[j] = mu
            var[j] = float(np.sum(w * dv * dv))
            m3[j] = float(np.sum(w * dv**3))
            m4[j] = float(np.sum(w * dv**4))
            q05[j] = _cornish_fisher(mean[j], var[j], m3[j], m4[j], _Z_TABLE["q05"])
            q95[j] = _cornish_fisher(mean[j], var[j], m3[j], m4[j], _Z_TABLE["q95"])
        else:
            p = latent_pos[j]
            cm = np.array([r["x"][p] for r in records])
            cv = cond_vars[:, p]
            cs = cond_skew[:, p]
            # first-order third-derivative mean shift: delta = 0.5 * t * sigma^4
            cm = cm + 0.5 * cs / np.maximum(cv, 1e-12)
            mu = float(np.sum(w * cm))
            dv = cm - mu
            mean[j] = mu
            var[j] = float(np.sum(w * (cv + dv * dv)))
            m3[j] = float(np.sum(w * (dv**3 + 3.0 * dv * cv + cs)))
            m4[j] = float(np.sum(w * (dv**4 + 6.0 * dv * dv * cv + 3.0 * cv * cv)))
            qs = _mixture_quantiles(cm, cv, w, np.array([0.05, 0.95]))
            q05[j], q95[j] = qs[0], qs[1]

    # ------------------------------------------------------------------ #
    # 7. Numerical safety: strictly positive variance, ordered quantiles.
    # ------------------------------------------------------------------ #
    var = np.maximum(var, 1e-8)
    q05 = np.minimum(q05, mean - 1e-6)
    q95 = np.maximum(q95, mean + 1e-6)
    q05 = np.where(np.isfinite(q05), q05, mean - np.sqrt(var))
    q95 = np.where(np.isfinite(q95), q95, mean + np.sqrt(var))

    return {
        "mean": mean.astype(np.float64),
        "var": var.astype(np.float64),
        "q05": q05.astype(np.float64),
        "q95": q95.astype(np.float64),
    }
