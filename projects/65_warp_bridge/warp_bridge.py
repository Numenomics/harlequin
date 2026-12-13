"""Project 65: Optimal Warp-Bridge Evidence Estimator (`warp_bridge.py`).

Implements Meng-Wong optimal bridge sampling (Meng & Wong 1996) paired with an
invertible affine + per-coordinate sinh-arcsinh normalizing warp
(``_WarpedGaussian``, exact Jacobian) and a defensive Student-t mixture proposal,
under a strict ``<= target.max_evals`` evaluation budget.

Pipeline (all target calls go through metered methods):
  1. Multi-start L-BFGS-B mode discovery + central-difference full Hessians at
     each deduplicated mode, weighted by Laplace evidence ``lp_k + log|det L_k|``.
  2. A small pilot batch from the initial Laplace mixture fits the per-coordinate
     sinh-arcsinh warp parameters ``(eps, delta)`` via regularized weighted
     maximum likelihood (no extra target calls), then freezes the proposal ``q``.
  3. The remaining budget is split between:
       - ``n2`` antithetic QMC draws ``y_j ~ q``
       - ``n1`` genuine target draws ``x_i ~ p`` from an Independent
         Metropolis-Hastings (IMH) chain using the frozen defensive mixture ``q``
         (with burn-in discarded).
  4. The standard Meng-Wong optimal bridge fixed point is solved strictly in
     log-space with zero weight trimming.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

_TWO_PI = 2.0 * math.pi
_LOG_TWO_PI = math.log(_TWO_PI)

_DEFENSIVE_WEIGHT = 0.05
_DEFENSIVE_NU = 5.0
_MAX_MODES = 6
_PILOT_SAMPLES = 48
_IMH_BURN = 24


# --------------------------------------------------------------------------- #
# Numerics helpers                                                             #
# --------------------------------------------------------------------------- #
def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    a = np.asarray(a, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    out = np.squeeze(out, axis=axis) if axis is not None else out
    if axis is None:
        return float(out.reshape(-1)[0])
    return out


def _logmeanexp(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    if a.size == 0:
        return 0.0
    m = float(np.max(a))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.mean(np.exp(a - m))))


def _norm_ppf(p: np.ndarray) -> np.ndarray:
    """Acklam's inverse normal CDF (~1e-9 accuracy)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    out = np.empty_like(p)
    lo = p < plow
    hi = p > phigh
    mid = ~(lo | hi)
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p[lo]))
        out[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                  ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p[hi]))
        out[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                   ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
                   (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    return out


_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
)


def _van_der_corput(idx: np.ndarray, base: int) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64).copy()
    f = np.ones_like(idx, dtype=np.float64)
    r = np.zeros(idx.shape[0], dtype=np.float64)
    b = float(base)
    while np.any(idx > 0):
        f /= b
        r += f * (idx % base)
        idx //= base
    return r


def _halton(n: int, dim: int, rng: np.random.Generator, start: int = 1) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, dim))
    idx = np.arange(start, start + n, dtype=np.int64)
    out = np.empty((n, dim), dtype=np.float64)
    shift = rng.uniform(0.0, 1.0, size=dim)
    for k in range(dim):
        base = _PRIMES[k % len(_PRIMES)]
        out[:, k] = (_van_der_corput(idx, base) + shift[k]) % 1.0
    return np.clip(out, 1e-12, 1.0 - 1e-12)


# --------------------------------------------------------------------------- #
# Invertible warp: affine + per-coordinate sinh-arcsinh (exact Jacobian)       #
# --------------------------------------------------------------------------- #
class _WarpedGaussian:
    """Gaussian base pushed through T(z) = mu + L h(z),
    h_k(z_k) = sinh((asinh(z_k) + eps_k) / delta_k).
    """

    def __init__(self, mu, L, eps=None, delta=None, weight=1.0):
        self.mu = np.asarray(mu, dtype=np.float64).ravel()
        self.dim = self.mu.shape[0]
        self.L = np.asarray(L, dtype=np.float64).reshape(self.dim, self.dim)
        self.log_det_L = float(np.sum(np.log(np.clip(np.diag(self.L), 1e-12, None))))
        self.eps = np.zeros(self.dim, dtype=np.float64) if eps is None else np.asarray(eps, dtype=np.float64).ravel()
        self.delta = np.ones(self.dim, dtype=np.float64) if delta is None else np.clip(
            np.asarray(delta, dtype=np.float64).ravel(), 0.25, 4.0
        )
        self.weight = float(weight)
        self._Linv = np.linalg.inv(self.L)

    def _h(self, z: np.ndarray) -> np.ndarray:
        arg = np.clip((np.arcsinh(z) + self.eps) / self.delta, -20.0, 20.0)
        return np.sinh(arg)

    def _h_inv(self, u: np.ndarray) -> np.ndarray:
        arg = np.clip(self.delta * np.arcsinh(u) - self.eps, -20.0, 20.0)
        return np.sinh(arg)

    def _log_hprime(self, z: np.ndarray) -> np.ndarray:
        arg = np.clip((np.arcsinh(z) + self.eps) / self.delta, -20.0, 20.0)
        # log cosh(arg) = |arg| + log1p(exp(-2|arg|)) - log(2)
        abs_arg = np.abs(arg)
        log_cosh = abs_arg + np.log1p(np.exp(-2.0 * abs_arg)) - math.log(2.0)
        log_den = np.log(self.delta) + 0.5 * np.log1p(z * z)
        return log_cosh - log_den

    def forward(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        return self.mu[None, :] + self._h(z) @ self.L.T

    def inverse(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        u = (x - self.mu[None, :]) @ self._Linv.T
        return self._h_inv(u)

    def log_abs_det_jac_forward(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        return self.log_det_L + np.sum(self._log_hprime(z), axis=-1)

    def _base_normals(self, n: int, rng: np.random.Generator, qmc: bool, antithetic: bool) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, self.dim))
        n_base = (n + 1) // 2 if antithetic else n
        if qmc:
            z = _norm_ppf(_halton(n_base, self.dim, rng))
        else:
            z = rng.normal(0.0, 1.0, size=(n_base, self.dim))
        if antithetic:
            z = np.vstack([z, -z])
        return z[:n]

    def sample(self, n: int, rng: np.random.Generator, qmc: bool = True, antithetic: bool = True) -> np.ndarray:
        z = self._base_normals(n, rng, qmc=qmc, antithetic=antithetic)
        return self.forward(z)

    def log_density(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        z = self.inverse(x)
        log_base = -0.5 * np.sum(z * z, axis=-1) - 0.5 * self.dim * _LOG_TWO_PI
        return log_base - self.log_abs_det_jac_forward(z)


class _StudentTDefensive:
    """Multivariate Student-t defensive component with exact normalized density."""

    def __init__(self, mu, scale_chol, nu=_DEFENSIVE_NU, weight=_DEFENSIVE_WEIGHT):
        self.mu = np.asarray(mu, dtype=np.float64).ravel()
        self.dim = self.mu.shape[0]
        self.scale_chol = np.asarray(scale_chol, dtype=np.float64).reshape(self.dim, self.dim)
        self.nu = float(nu)
        self.weight = float(weight)
        self._log_det = float(np.sum(np.log(np.clip(np.diag(self.scale_chol), 1e-12, None))))
        self._scale_inv = np.linalg.inv(self.scale_chol)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, self.dim))
        z = rng.normal(0.0, 1.0, size=(n, self.dim))
        g = np.clip(rng.gamma(self.nu / 2.0, 2.0, size=n), 1e-12, None)
        scale = np.sqrt(self.nu / g)
        return self.mu[None, :] + (z @ self.scale_chol.T) * scale[:, None]

    def log_density(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diff = (x - self.mu[None, :]) @ self._scale_inv.T
        q = np.sum(diff * diff, axis=-1)
        nu, d = self.nu, self.dim
        return (
            math.lgamma((nu + d) / 2.0)
            - math.lgamma(nu / 2.0)
            - 0.5 * d * math.log(nu * math.pi)
            - self._log_det
            - 0.5 * (nu + d) * np.log1p(q / nu)
        )


def _alloc_counts(weights: np.ndarray, n: int) -> np.ndarray:
    k = weights.shape[0]
    if k == 0 or n <= 0:
        return np.zeros(k, dtype=int)
    probs = weights / weights.sum()
    raw = probs * n
    counts = np.floor(raw).astype(int)
    rem = n - int(counts.sum())
    if rem > 0:
        order = np.argsort(-(raw - counts))
        for i in range(rem):
            counts[order[i % k]] += 1
    return counts


class _MixtureProposal:
    """Defensive mixture of warped-Gaussians + Student-t (exact normalized q)."""

    def __init__(self, components, defensive=None):
        self.components = list(components)
        self.defensive = defensive
        w = np.clip(np.array([c.weight for c in self.components], dtype=np.float64), 1e-6, None)
        w_def = self.defensive.weight if self.defensive is not None else 0.0
        total = float(w.sum()) + w_def
        self._w = w / total
        self._w_def = w_def / total
        self.dim = self.components[0].dim if self.components else self.defensive.dim

    def sample(self, n: int, rng: np.random.Generator, qmc: bool = True) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, self.dim))
        if not qmc:
            # Independent i.i.d. sampling (used for IMH proposals).
            probs = np.append(self._w, self._w_def) if self.defensive is not None else self._w
            probs = probs / probs.sum()
            comp_ids = rng.choice(len(probs), size=n, p=probs)
            out = np.empty((n, self.dim), dtype=np.float64)
            for idx, comp in enumerate(self.components):
                mask = comp_ids == idx
                cnt = int(mask.sum())
                if cnt > 0:
                    out[mask] = comp.sample(cnt, rng, qmc=False, antithetic=False)
            if self.defensive is not None:
                mask = comp_ids == len(self.components)
                cnt = int(mask.sum())
                if cnt > 0:
                    out[mask] = self.defensive.sample(cnt, rng)
            return out

        n_def = min(int(round(n * self._w_def)) if self.defensive is not None else 0, n)
        n_main = n - n_def
        parts = []
        if n_main > 0 and self.components:
            counts = _alloc_counts(self._w, n_main)
            single_qmc = len(self.components) == 1
            for comp, c in zip(self.components, counts):
                if c > 0:
                    parts.append(comp.sample(int(c), rng, qmc=single_qmc, antithetic=True))
        if n_def > 0 and self.defensive is not None:
            parts.append(self.defensive.sample(n_def, rng))
        x = np.vstack(parts) if parts else np.zeros((0, self.dim))
        return x[:n]

    def log_density(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = x.shape[0]
        terms = [math.log(w) + comp.log_density(x) for w, comp in zip(self._w, self.components)]
        if self.defensive is not None and self._w_def > 0.0:
            terms.append(math.log(self._w_def) + self.defensive.log_density(x))
        stacked = np.stack(terms, axis=0) if terms else np.full((1, n), -1e300)
        return _logsumexp(stacked, axis=0)


# --------------------------------------------------------------------------- #
# Mode discovery, full-Hessian preconditioning, and sinh-arcsinh warp fitting  #
# --------------------------------------------------------------------------- #
def _afford(target, n: int, reserve: int) -> bool:
    cap = int(getattr(target, "max_evals", 1000))
    used = int(getattr(target, "total_calls", 0))
    return used + n <= cap - reserve


def _lbfgs_mode(target, x0: np.ndarray, maxfun: int, reserve: int) -> tuple[np.ndarray, float]:
    """L-BFGS-B ascent on log p_tilde with strict budget enforcement."""
    best = {"x": np.array(x0, dtype=np.float64).ravel().copy(), "lp": -np.inf}

    def obj(x: np.ndarray):
        if not _afford(target, 1, reserve):
            raise StopIteration
        lp, g = target.value_and_grad(x)
        if not (math.isfinite(lp) and np.all(np.isfinite(g))):
            return 1e30, np.zeros_like(x)
        if lp > best["lp"]:
            best["lp"] = float(lp)
            best["x"] = np.array(x, dtype=np.float64).copy()
        return -float(lp), -np.asarray(g, dtype=np.float64)

    try:
        minimize(
            obj,
            best["x"],
            jac=True,
            method="L-BFGS-B",
            options={"maxfun": maxfun, "maxiter": maxfun, "ftol": 1e-8, "gtol": 1e-5},
        )
    except (StopIteration, Exception):
        pass
    return best["x"], best["lp"]


def _estimate_precision(target, x: np.ndarray, reserve: int, eps: float = 1e-3) -> np.ndarray:
    dim = target.dim
    x = np.asarray(x, dtype=np.float64).ravel()
    H = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        if not _afford(target, 2, reserve):
            return np.eye(dim)
        e = np.zeros(dim)
        e[j] = eps
        try:
            gp = target.grad_log_prob(x + e)
            gm = target.grad_log_prob(x - e)
        except Exception:
            return np.eye(dim)
        if not (np.all(np.isfinite(gp)) and np.all(np.isfinite(gm))):
            return np.eye(dim)
        H[:, j] = (gp - gm) / (2.0 * eps)
    precision = -0.5 * (H + H.T)
    try:
        w, V = np.linalg.eigh(precision)
    except np.linalg.LinAlgError:
        return np.eye(dim)
    w = np.clip(w, 1e-3, 1e8)
    return (V * w) @ V.T


def _cov_to_chol(precision: np.ndarray, floor: float = 1e-6, cap: float = 1e3) -> np.ndarray:
    dim = precision.shape[0]
    try:
        cov = np.linalg.inv(precision)
    except np.linalg.LinAlgError:
        cov = np.eye(dim)
    cov = 0.5 * (cov + cov.T)
    try:
        w, V = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return np.eye(dim)
    w = np.clip(w, floor, cap)
    cov = (V * w) @ V.T
    try:
        return np.linalg.cholesky(cov + 1e-9 * np.eye(dim))
    except np.linalg.LinAlgError:
        return np.diag(np.sqrt(np.clip(np.diag(cov), floor, cap)))


def _dedupe_modes(modes, logps, tol: float = 0.4):
    logps = np.asarray(logps, dtype=np.float64)
    order = list(np.argsort(-logps))
    kept: list[np.ndarray] = []
    kept_lp: list[float] = []
    for idx in order:
        if not math.isfinite(logps[idx]):
            continue
        m = modes[idx]
        if any(np.linalg.norm(m - k) < tol for k in kept):
            continue
        kept.append(np.asarray(m, dtype=np.float64).copy())
        kept_lp.append(float(logps[idx]))
        if len(kept) >= _MAX_MODES:
            break
    return kept, kept_lp


def _fit_sinh_arcsinh_warp(
    comp: _WarpedGaussian,
    x_pilot: np.ndarray,
    weights: np.ndarray,
    reg: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-coordinate sinh-arcsinh (eps, delta) by regularized weighted MLE.

    Uses already-evaluated pilot draws (zero extra target calls). Regularizes
    toward (eps=0, delta=1) so Gaussian components stay unwarped while skewed or
    heavy-tailed components activate nonlinear warping.
    """
    u = (x_pilot - comp.mu[None, :]) @ comp._Linv.T
    w = weights / max(float(np.sum(weights)), 1e-300)
    n_eff = 1.0 / max(float(np.sum(w * w)), 1e-12)
    if n_eff < 3.0:
        return np.zeros(comp.dim), np.ones(comp.dim)

    asinh_u = np.arcsinh(u)
    log_denom_u = 0.5 * np.log1p(u * u)
    eps_fit = np.zeros(comp.dim, dtype=np.float64)
    delta_fit = np.ones(comp.dim, dtype=np.float64)

    for k in range(comp.dim):
        au = asinh_u[:, k]
        ldu = log_denom_u[:, k]

        def neg_wll(params):
            e_val, log_d = float(params[0]), float(params[1])
            d_val = math.exp(log_d)
            arg = np.clip(d_val * au - e_val, -15.0, 15.0)
            z = np.sinh(arg)
            # log|dz/du| = log(d_val) + log cosh(arg) - 0.5*log(1+u^2)
            abs_arg = np.abs(arg)
            log_cosh = abs_arg + np.log1p(np.exp(-2.0 * abs_arg)) - math.log(2.0)
            log_p = -0.5 * z * z + log_d + log_cosh - ldu
            penalty = reg * (e_val * e_val + log_d * log_d)
            return -float(np.sum(w * log_p)) + penalty

        res = minimize(
            neg_wll,
            x0=np.array([0.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(-1.5, 1.5), (-0.7, 0.7)],
            options={"maxiter": 25},
        )
        if res.success or math.isfinite(res.fun):
            e_hat = float(res.x[0])
            d_hat = math.exp(float(res.x[1]))
            # Only activate if it meaningfully improves the regularized objective.
            if float(res.fun) < neg_wll((0.0, 0.0)) - 1e-3:
                eps_fit[k] = e_hat
                delta_fit[k] = d_hat

    return eps_fit, delta_fit


def _fit_proposal(target, rng: np.random.Generator, reserve: int) -> _MixtureProposal:
    """Discover modes, compute full Hessians, Laplace-weight, and warp via pilot."""
    dim = target.dim
    n_restarts = 8 if dim <= 8 else 5
    maxfun_per_restart = 18

    anchors = [np.zeros(dim)]
    for _ in range(n_restarts - 1):
        anchors.append(rng.normal(0.0, 1.6, size=dim))

    modes = []
    logps = []
    for a in anchors:
        if not _afford(target, 3, reserve):
            break
        x_star, lp = _lbfgs_mode(target, a, maxfun=maxfun_per_restart, reserve=reserve)
        if math.isfinite(lp):
            modes.append(x_star)
            logps.append(lp)

    if not modes:
        kept = [np.zeros(dim)]
        kept_lp = [0.0]
    else:
        kept, kept_lp = _dedupe_modes(modes, logps, tol=0.45)
        if not kept:
            best_i = int(np.argmax(logps))
            kept = [np.asarray(modes[best_i], dtype=np.float64).copy()]
            kept_lp = [float(logps[best_i])]

    # Build Laplace components weighted by Laplace evidence: lp_k + log|det L_k|.
    components = []
    log_evidences = []
    for mu, lp in zip(kept, kept_lp):
        precision = _estimate_precision(target, mu, reserve)
        L = _cov_to_chol(precision)
        comp = _WarpedGaussian(mu=mu, L=L, eps=np.zeros(dim), delta=np.ones(dim), weight=1.0)
        components.append(comp)
        log_evidences.append(lp + comp.log_det_L)

    if not components:
        components = [_WarpedGaussian(mu=np.zeros(dim), L=np.eye(dim), weight=1.0)]
        log_evidences = [0.0]

    log_ev = np.asarray(log_evidences, dtype=np.float64)
    log_ev = log_ev - float(np.max(log_ev))
    w_ev = np.exp(np.clip(log_ev, -30.0, 0.0))
    w_ev /= float(np.sum(w_ev))
    # Light floor so no discovered mode is completely starved.
    k = len(components)
    w_ev = 0.96 * w_ev + 0.04 / k
    for comp, w in zip(components, w_ev):
        comp.weight = float(w)

    global_mu = np.average(np.vstack([c.mu for c in components]), axis=0, weights=w_ev)
    avg_L = np.mean(np.stack([c.L for c in components]), axis=0)
    def_scale = avg_L * 2.5 + 0.1 * np.eye(dim)
    defensive = _StudentTDefensive(
        mu=global_mu, scale_chol=def_scale, nu=_DEFENSIVE_NU, weight=_DEFENSIVE_WEIGHT
    )
    init_prop = _MixtureProposal(components, defensive=defensive)

    # Pilot batch to fit sinh-arcsinh warp parameters (eps, delta) per component.
    if _afford(target, _PILOT_SAMPLES, reserve):
        x_pilot = init_prop.sample(_PILOT_SAMPLES, rng, qmc=True)
        lp_pilot = np.asarray(target.log_prob_batch(x_pilot), dtype=np.float64).ravel()
        lq_pilot = init_prop.log_density(x_pilot)
        lw_pilot = lp_pilot - lq_pilot
        finite = np.isfinite(lw_pilot)
        if int(np.sum(finite)) >= 12:
            x_f = x_pilot[finite]
            lw_f = lw_pilot[finite]
            lw_f -= float(np.max(lw_f))
            w_f = np.exp(np.clip(lw_f, -50.0, 0.0))
            w_f /= float(np.sum(w_f))

            # Soft-assign pilot draws to components via component responsibilities.
            log_resp = np.stack(
                [math.log(init_prop._w[i]) + c.log_density(x_f) for i, c in enumerate(components)],
                axis=0,
            )
            log_resp -= _logsumexp(log_resp, axis=0)[None, :]
            resp = np.exp(log_resp)

            warped_components = []
            for i, c in enumerate(components):
                w_comp = w_f * resp[i]
                eps_k, delta_k = _fit_sinh_arcsinh_warp(c, x_f, w_comp)
                warped_components.append(
                    _WarpedGaussian(mu=c.mu, L=c.L, eps=eps_k, delta=delta_k, weight=c.weight)
                )
            return _MixtureProposal(warped_components, defensive=defensive)

    return init_prop


# --------------------------------------------------------------------------- #
# Genuine target sampling via Independent Metropolis-Hastings (IMH)            #
# --------------------------------------------------------------------------- #
def _imh_sample_p(
    target,
    proposal: _MixtureProposal,
    n_samples: int,
    n_burn: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw genuine target samples x_i ~ p via Independent MH with proposal q.

    Because proposals in IMH are i.i.d. from the frozen proposal q, all
    ``n_burn + n_samples`` target densities are evaluated in a single batched
    call, followed by the exact sequential Metropolis-Hastings accept/reject
    loop. Returns ``(log_pt_p, log_q_p)`` for the ``n_samples`` post-burn draws.
    """
    n_total = n_burn + n_samples
    x_prop = proposal.sample(n_total, rng, qmc=False)
    x_prop = np.nan_to_num(x_prop, nan=0.0, posinf=0.0, neginf=0.0)
    lp_prop = np.asarray(target.log_prob_batch(x_prop), dtype=np.float64).ravel()
    lp_prop = np.where(np.isfinite(lp_prop), lp_prop, -1e300)
    lq_prop = np.asarray(proposal.log_density(x_prop), dtype=np.float64).ravel()
    lq_prop = np.where(np.isfinite(lq_prop), lq_prop, -1e300)

    lw_prop = lp_prop - lq_prop
    # Initialize chain at step 0 (first proposal), then run exact IMH transitions.
    cur_lp = float(lp_prop[0])
    cur_lq = float(lq_prop[0])
    cur_lw = float(lw_prop[0])

    out_lp = np.empty(n_samples, dtype=np.float64)
    out_lq = np.empty(n_samples, dtype=np.float64)
    log_u = np.log(rng.uniform(1e-15, 1.0, size=n_total))

    for t in range(1, n_total):
        log_alpha = float(lw_prop[t]) - cur_lw
        if log_alpha >= 0.0 or log_u[t] < log_alpha:
            cur_lp = float(lp_prop[t])
            cur_lq = float(lq_prop[t])
            cur_lw = float(lw_prop[t])
        if t >= n_burn:
            out_lp[t - n_burn] = cur_lp
            out_lq[t - n_burn] = cur_lq

    # If n_burn == 0, index 0 was not written in the loop above.
    if n_burn == 0 and n_samples > 0:
        out_lp[0] = float(lp_prop[0])
        out_lq[0] = float(lq_prop[0])

    return out_lp, out_lq


# --------------------------------------------------------------------------- #
# Exact log-space Meng-Wong optimal bridge fixed point                         #
# --------------------------------------------------------------------------- #
def _is_estimate(log_pt: np.ndarray, log_q: np.ndarray) -> float:
    return _logmeanexp(log_pt - log_q)


def _mw_bridge_logspace(
    log_pt_q: np.ndarray,
    log_q_q: np.ndarray,
    log_pt_p: np.ndarray,
    log_q_p: np.ndarray,
    log_z0: float,
    iters: int = 200,
    tol: float = 1e-11,
) -> float:
    """Solve the Meng-Wong optimal bridge equation strictly in log-space.

    With n1 draws x_i ~ p and n2 draws y_j ~ q, s1 = n1/(n1+n2), s2 = n2/(n1+n2),
    and l = log p_tilde - log q:

      log Z_{t+1} = logmeanexp_j [ l_q(y_j) - logaddexp(log s1 + l_q(y_j) - log Z_t, log s2) ]
                  - logmeanexp_i [          - logaddexp(log s1 + l_p(x_i) - log Z_t, log s2) ]
    """
    l_q = np.asarray(log_pt_q, dtype=np.float64) - np.asarray(log_q_q, dtype=np.float64)
    l_p = np.asarray(log_pt_p, dtype=np.float64) - np.asarray(log_q_p, dtype=np.float64)
    n1 = l_p.size
    n2 = l_q.size
    if n1 == 0 or n2 == 0:
        return float(log_z0)

    log_s1 = math.log(n1 / (n1 + n2))
    log_s2 = math.log(n2 / (n1 + n2))
    log_z = float(log_z0) if math.isfinite(log_z0) else 0.0

    for _ in range(iters):
        log_den_q = np.logaddexp(log_s1 + l_q - log_z, log_s2)
        log_den_p = np.logaddexp(log_s1 + l_p - log_z, log_s2)
        log_num = _logmeanexp(l_q - log_den_q)
        log_den = _logmeanexp(-log_den_p)
        log_z_new = log_num - log_den
        if not math.isfinite(log_z_new):
            break
        if abs(log_z_new - log_z) < tol:
            log_z = log_z_new
            break
        log_z = log_z_new
    return float(log_z)


# --------------------------------------------------------------------------- #
# Public entry point                                                           #
# --------------------------------------------------------------------------- #
def estimate_log_z(target, seed: int = 0) -> float:
    """Optimal Warp-Bridge estimate of log Z under ``<= target.max_evals``."""
    rng = np.random.default_rng(seed)
    dim = int(getattr(target, "dim", 1))
    max_evals = int(getattr(target, "max_evals", 1000))

    # Reserve at least half the budget for the frozen-proposal bridge draws.
    bridge_reserve = max(min(500, max_evals // 2), 20)
    try:
        proposal = _fit_proposal(target, rng, reserve=bridge_reserve)
    except Exception:
        proposal = _MixtureProposal(
            [_WarpedGaussian(mu=np.zeros(dim), L=np.eye(dim), weight=1.0)],
            defensive=None,
        )

    used = int(getattr(target, "total_calls", 0))
    remaining = max(max_evals - used, 0)
    if remaining < 4:
        return 0.0

    # Split remaining budget: ~55% for q-draws (antithetic QMC), ~45% for IMH p-draws.
    n_imh_total = max(min(int(round(remaining * 0.45)), remaining - 2), 2)
    n_burn = min(_IMH_BURN, max(n_imh_total // 5, 1))
    n1 = n_imh_total - n_burn
    n2 = remaining - n_imh_total

    # 1. Draw y_j ~ q (antithetic QMC) and evaluate target.
    y_q = proposal.sample(n2, rng, qmc=True)
    y_q = np.nan_to_num(y_q, nan=0.0, posinf=0.0, neginf=0.0)
    log_pt_q = np.asarray(target.log_prob_batch(y_q), dtype=np.float64).ravel()
    log_pt_q = np.where(np.isfinite(log_pt_q), log_pt_q, -1e300)
    log_q_q = np.asarray(proposal.log_density(y_q), dtype=np.float64).ravel()
    log_q_q = np.where(np.isfinite(log_q_q), log_q_q, -1e300)

    log_z_is = _is_estimate(log_pt_q, log_q_q)
    if not math.isfinite(log_z_is):
        log_z_is = 0.0

    # 2. Draw genuine x_i ~ p via Independent MH with the frozen proposal q.
    if n1 >= 2:
        log_pt_p, log_q_p = _imh_sample_p(target, proposal, n_samples=n1, n_burn=n_burn, rng=rng)
        log_z_bridge = _mw_bridge_logspace(
            log_pt_q=log_pt_q,
            log_q_q=log_q_q,
            log_pt_p=log_pt_p,
            log_q_p=log_q_p,
            log_z0=log_z_is,
        )
        if math.isfinite(log_z_bridge):
            return float(log_z_bridge)

    return float(log_z_is)
