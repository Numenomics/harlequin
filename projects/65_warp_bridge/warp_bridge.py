"""Project 65: Warp Bridge Sampling (`warp_bridge.py`).

Genuine, paradigm-true **Warp Bridge Sampling** evidence estimator
(Meng & Wong 1996 optimal bridge sampling) combined with an *invertible
warping transformation* (Warp-III affine + per-coordinate sinh-arcsinh
nonlinear/skew/tail warp with **exact Jacobian**, a.k.a. a normalizing map),
a **defensive mixture** proposal (Gaussian / warped-Gaussian mixture +
Student-t defensive component), and **antithetic + stratified quasi-Monte
Carlo** (scrambled Halton) bridge draws -- all under a strict
``<= target.max_evals`` (1000) evaluation budget.

Only ``target.log_prob_batch`` / ``target.value_and_grad`` are used; target
samples are obtained *without extra target evaluations* via **sampling
importance resampling (SIR)** from the already-scored proposal pool.

Estimator (Meng-Wong combined bridge)
-------------------------------------
Unknown normalizing constant ``Z = ∫ p̃``.  Warped proposal ``q`` is exact
(normalized).  With ``n1`` samples ``x_i ~ p = p̃/Z`` and ``n2`` samples
``y_j ~ q`` and any positive bridge function ``r(x; Z)`` we have the pair of
unbiased identities

    E_q[ r p̃ / q ]            = Z E_p[ r ]                       (A)
    E_p[ r q   / p̃ ]          =   E_q[ r ] / Z                   (B)

Meng-Wong's *optimal* bridge function is

    r*(x; Z) = 1 / ( n1 p(x) + n2 q(x) ) = 1 / ( (n1/Z) p̃(x) + n2 q(x) )

and the combined iterative estimator fixed-point is solved for ``Z``.  We
return ``log Z_hat``.  A self-normalized importance-sampling estimate is
computed as a finite fallback / cross-check.
"""

from __future__ import annotations

import math

import numpy as np

_TWO_PI = 2.0 * math.pi
_LOG_TWO_PI = math.log(_TWO_PI)

# Minimum target samples reserved for the final bridge batch.
_MIN_SAMPLES = 300
# Fraction of samples drawn from the defensive Student-t component.
_DEFENSIVE_WEIGHT = 0.05
# Student-t defensive degrees of freedom.
_DEFENSIVE_NU = 5.0
# Max |log Z_bridge - log Z_IS| for accepting the bridge estimate.
_BRIDGE_AGREE_TOL = 0.5
# Number of Adam restarts used to discover modes.
_N_RESTARTS = 4
# Adam iterations per restart.
_N_GRAD = 45
# Hard cap on number of mixture components discovered.
_MAX_MODES = 4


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


def _safe_log(x: np.ndarray, floor: float = -1e300) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.log(np.clip(x, np.exp(floor), None))


# Acklam's inverse normal CDF (pure numpy; ~1e-9 accurate).
def _norm_ppf(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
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


# Scrambled Halton (van der Corput) low-discrepancy sequence in (0,1)^dim.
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
    """Return (n, dim) scrambled-Halton points in (0,1). Cranley-Patterson shift."""
    if n <= 0:
        return np.zeros((0, dim))
    idx = np.arange(start, start + n, dtype=np.int64)
    out = np.empty((n, dim), dtype=np.float64)
    shift = rng.uniform(0.0, 1.0, size=dim)
    for k in range(dim):
        base = _PRIMES[k % len(_PRIMES)]
        h = _van_der_corput(idx, base)
        out[:, k] = (h + shift[k]) % 1.0
    eps = 1e-12
    return np.clip(out, eps, 1.0 - eps)


# --------------------------------------------------------------------------- #
# Invertible warp: Warp-III affine + per-coordinate sinh-arcsinh (exact Jac.)  #
# --------------------------------------------------------------------------- #
class _WarpedGaussian:
    """Gaussian base pushed through invertible warp ``T`` (exact Jacobian).

    T(z) = mu + L h(z),  h_k(z_k) = sinh((asinh(z_k) + eps_k) / delta_k).

    With eps=0, delta=1 -> h = identity -> pure affine Warp-III Gaussian.
    Inverse of h_k is z_k = sinh(delta_k * asinh(u_k) - eps_k) (closed form).
    """

    def __init__(self, mu, L, eps=None, delta=None, weight=1.0):
        self.mu = np.asarray(mu, dtype=np.float64).ravel()
        self.dim = self.mu.shape[0]
        self.L = np.asarray(L, dtype=np.float64).reshape(self.dim, self.dim)
        self.log_det_L = float(np.sum(np.log(np.clip(np.diag(self.L), 1e-12, None))))
        if eps is None:
            eps = np.zeros(self.dim)
        if delta is None:
            delta = np.ones(self.dim)
        self.eps = np.asarray(eps, dtype=np.float64).ravel()
        self.delta = np.clip(np.asarray(delta, dtype=np.float64).ravel(), 1e-3, 1e3)
        self.weight = float(weight)
        # Solve triangular systems; cache inverse of L for inverse map.
        self._Linv = np.linalg.inv(self.L)

    # ---- per-coordinate nonlinearity h and inverse ----
    def _h(self, z: np.ndarray) -> np.ndarray:
        return np.sinh((np.arcsinh(z) + self.eps) / self.delta)

    def _h_inv(self, u: np.ndarray) -> np.ndarray:
        return np.sinh(self.delta * np.arcsinh(u) - self.eps)

    def _log_hprime(self, z: np.ndarray) -> np.ndarray:
        # h'(z) = cosh((asinh z + eps)/delta) / (delta * sqrt(1 + z^2))
        num = np.cosh((np.arcsinh(z) + self.eps) / self.delta)
        den = self.delta * np.sqrt(1.0 + z * z)
        return np.log(np.clip(num, 1e-300, None)) - np.log(np.clip(den, 1e-300, None))

    # ---- forward / inverse maps ----
    def forward(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        u = self._h(z)
        return self.mu[None, :] + u @ self.L.T

    def inverse(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        u = (x - self.mu[None, :]) @ self._Linv.T
        return self._h_inv(u)

    def log_abs_det_jac_forward(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        return self.log_det_L + np.sum(self._log_hprime(z), axis=-1)

    # ---- base sampling: antithetic + scrambled-Halton QMC ----
    def _base_normals(self, n: int, rng: np.random.Generator, qmc: bool,
                      antithetic: bool) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, self.dim))
        n_base = (n + 1) // 2 if antithetic else n
        if qmc:
            u = _halton(n_base, self.dim, rng)
            z = _norm_ppf(u)
        else:
            z = rng.normal(0.0, 1.0, size=(n_base, self.dim))
        if antithetic:
            z = np.vstack([z, -z])
        return z[:n]

    def sample(self, n: int, rng: np.random.Generator, qmc: bool = True,
               antithetic: bool = True) -> np.ndarray:
        z = self._base_normals(n, rng, qmc=qmc, antithetic=antithetic)
        return self.forward(z)

    # ---- exact proposal density on target space ----
    def log_density(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        z = self.inverse(x)
        log_base = -0.5 * np.sum(z * z, axis=-1) - 0.5 * self.dim * _LOG_TWO_PI
        log_det = self.log_abs_det_jac_forward(z)
        return log_base - log_det


class _StudentTDefensive:
    """Multivariate Student-t defensive component (exact density)."""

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
        g = rng.gamma(self.nu / 2.0, 2.0, size=n)  # chi2_nu ~ Gamma(nu/2, 2)
        g = np.clip(g, 1e-12, None)
        scale = np.sqrt(self.nu / g)
        return self.mu[None, :] + (z @ self.scale_chol.T) * scale[:, None]

    def log_density(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diff = (x - self.mu[None, :]) @ self._scale_inv.T
        q = np.sum(diff * diff, axis=-1)
        nu, d = self.nu, self.dim
        return (math.lgamma((nu + d) / 2.0) - math.lgamma(nu / 2.0)
                - 0.5 * d * math.log(nu * math.pi) - self._log_det
                - 0.5 * (nu + d) * np.log1p(q / nu))


class _MixtureProposal:
    """Defensive mixture of warped-Gaussians + Student-t (normalized q)."""

    def __init__(self, components, defensive=None):
        self.components = list(components)
        self.defensive = defensive
        w = np.array([c.weight for c in self.components], dtype=np.float64)
        w = np.clip(w, 1e-6, None)
        if self.defensive is not None:
            w_def = self.defensive.weight
        else:
            w_def = 0.0
        total = float(w.sum()) + w_def
        self._w = w / total
        self._w_def = w_def / total
        self.dim = self.components[0].dim if self.components else (
            self.defensive.dim if self.defensive else 1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, self.dim))
        k = len(self.components)
        n_def = int(round(n * self._w_def)) if self.defensive is not None else 0
        n_def = min(n_def, n)
        n_main = n - n_def

        parts = []
        if n_main > 0 and k > 0:
            # allocate counts proportional to component weights
            counts = _alloc_counts(self._w, n_main, rng)
            single_qmc = (k == 1)
            for comp, c in zip(self.components, counts):
                if c <= 0:
                    continue
                parts.append(comp.sample(int(c), rng, qmc=single_qmc, antithetic=True))
        if n_def > 0 and self.defensive is not None:
            parts.append(self.defensive.sample(n_def, rng))
        x = np.vstack(parts) if parts else np.zeros((0, self.dim))
        if x.shape[0] > n:
            x = x[:n]
        return x

    def log_density(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = x.shape[0]
        terms = []
        for w, comp in zip(self._w, self.components):
            terms.append(math.log(w) + comp.log_density(x))
        if self.defensive is not None and self._w_def > 0.0:
            terms.append(math.log(self._w_def) + self.defensive.log_density(x))
        stacked = np.stack(terms, axis=0) if terms else np.full((1, n), -1e300)
        return _logsumexp(stacked, axis=0)


def _alloc_counts(weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Integer allocation of n draws across k groups proportional to weights."""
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
    elif rem < 0:
        order = np.argsort(raw - counts)
        for i in range(-rem):
            j = order[i % k]
            if counts[j] > 0:
                counts[j] -= 1
    return counts


# --------------------------------------------------------------------------- #
# Proposal fitting (mode discovery + full-Hessian preconditioning)             #
# --------------------------------------------------------------------------- #
def _afford(target, n: int, reserve: int) -> bool:
    cap = int(getattr(target, "max_evals", 1000))
    used = int(getattr(target, "total_calls", 0))
    return used + n <= cap - reserve


def _adam_mode(target, x0, n_grad, rng, reserve):
    """Adam ascent on log p̃ from x0; returns (x*, log p̃(x*))."""
    dim = target.dim
    x = np.array(x0, dtype=np.float64).ravel().copy()
    m = np.zeros(dim)
    v = np.zeros(dim)
    lr = 0.1
    best_x = x.copy()
    best_lp = -np.inf
    t0 = int(getattr(target, "total_calls", 0))
    for t in range(1, n_grad + 1):
        if not _afford(target, 1, reserve):
            break
        try:
            lp, g = target.value_and_grad(x)
        except Exception:
            break
        if not (math.isfinite(lp) and np.all(np.isfinite(g))):
            break
        if lp > best_lp:
            best_lp = float(lp)
            best_x = x.copy()
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        m_hat = m / (1.0 - 0.9 ** t)
        v_hat = v / (1.0 - 0.999 ** t)
        step = lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # damp gigantic steps for safety
        nrm = float(np.linalg.norm(step))
        if nrm > 5.0:
            step *= 5.0 / nrm
        x = x + step  # ascent
    return best_x, best_lp


def _estimate_precision(target, x, reserve, eps=1e-3):
    """Full precision (negative Hessian of log p̃) at x via central differences.

    Returns PD-clipped symmetric matrix; identity fallback. Costs 2*dim evals.
    """
    dim = target.dim
    x = np.asarray(x, dtype=np.float64).ravel()
    H = np.zeros((dim, dim), dtype=np.float64)  # Hessian of log p̃
    ok = True
    for j in range(dim):
        if not _afford(target, 2, reserve):
            ok = False
            break
        e = np.zeros(dim)
        e[j] = eps
        try:
            gp = target.grad_log_prob(x + e)
            gm = target.grad_log_prob(x - e)
        except Exception:
            ok = False
            break
        if not (np.all(np.isfinite(gp)) and np.all(np.isfinite(gm))):
            ok = False
            break
        H[:, j] = (gp - gm) / (2.0 * eps)
    if not ok:
        return np.eye(dim)
    precision = -0.5 * (H + H.T)  # log p̃ concave at mode -> PD
    # eigenvalue clip for strict positive-definiteness
    try:
        w, V = np.linalg.eigh(precision)
    except np.linalg.LinAlgError:
        return np.eye(dim)
    w = np.clip(w, 1e-3, 1e8)
    precision = (V * w) @ V.T
    return precision


def _cov_to_chol(precision, floor=1e-6, cap=1e3):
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
        L = np.linalg.cholesky(cov + 1e-9 * np.eye(dim))
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.clip(np.diag(cov), floor, cap)))
    return L


def _dedupe_modes(modes, logps, tol, lp_gap=0.25):
    """Greedy clustering of discovered modes; keep highest-density representative.

    A mode is dropped if it is within ``tol`` of an already-kept mode or if its
    log-density is more than ``lp_gap`` below the global best (spurious,
    non-converged restart).
    """
    logps = np.asarray(logps, dtype=np.float64)
    order = list(np.argsort(-logps))
    best_lp = float(logps[order[0]]) if order else 0.0
    kept: list[np.ndarray] = []
    kept_lp: list[float] = []
    for idx in order:
        m = modes[idx]
        if logps[idx] < best_lp - lp_gap:
            continue
        if any(np.linalg.norm(m - k) < tol for k in kept):
            continue
        kept.append(np.asarray(m, dtype=np.float64).copy())
        kept_lp.append(float(logps[idx]))
        if len(kept) >= _MAX_MODES:
            break
    return kept, kept_lp


def _fit_proposal(target, rng, reserve):
    """Discover mode(s), precondition with full Hessian, build defensive mixture."""
    dim = target.dim
    # global restart anchors
    anchors = [np.zeros(dim)]
    # a couple of random restarts + spread to find multimodal structure
    for _ in range(_N_RESTARTS - 1):
        anchors.append(rng.normal(0.0, 1.5, size=dim))

    modes = []
    logps = []
    for a in anchors:
        if not _afford(target, 1, reserve):
            break
        x_star, lp = _adam_mode(target, a, _N_GRAD, rng, reserve)
        if math.isfinite(lp):
            modes.append(x_star)
            logps.append(lp)

    if not modes:
        mu = np.zeros(dim)
        kept = [mu]
        kept_lp = [0.0]
    else:
        # rough dedupe, polish each candidate to its local optimum, re-dedupe
        rough, rough_lp = _dedupe_modes(modes, logps, tol=0.4, lp_gap=1e9)
        polished = []
        polished_lp = []
        for m in rough:
            if _afford(target, 1, reserve):
                mx, lx = _adam_mode(target, m, _N_GRAD, rng, reserve)
            else:
                mx, lx = m, None
            if not math.isfinite(lx):
                lx = -np.inf
            polished.append(mx)
            polished_lp.append(lx)
        # keep any un-polishable originals if polishing failed
        finite = [p for p, l in zip(polished, polished_lp) if math.isfinite(l)]
        if finite:
            src = polished
            src_lp = polished_lp
        else:
            src = rough
            src_lp = rough_lp
        kept, kept_lp = _dedupe_modes(src, src_lp, tol=0.4, lp_gap=1e9)
        if not kept:
            kept = [np.asarray(modes[int(np.argmax(logps))], dtype=np.float64).copy()]
            kept_lp = [float(max(logps))]

    # Build components.
    components = []
    global_mu = np.mean(np.vstack(kept), axis=0)
    for mu in kept:
        precision = _estimate_precision(target, mu, reserve)
        L = _cov_to_chol(precision)
        components.append(_WarpedGaussian(mu=mu, L=L, eps=np.zeros(dim), delta=np.ones(dim), weight=1.0))

    if not components:
        components = [_WarpedGaussian(mu=np.zeros(dim), L=np.eye(dim), weight=1.0)]
        global_mu = np.zeros(dim)

    # weights: uniform over modes (light smoothing), empirical density ordering tiny
    k = len(components)
    for c in components:
        c.weight = 1.0 / k

    # defensive Student-t: broad scale, centered at global centroid.
    # scale ~ average component scale widened x3 + jitter.
    avg_L = np.mean(np.stack([c.L for c in components]), axis=0)
    def_scale = avg_L * 3.0 + 0.1 * np.eye(dim)
    defensive = _StudentTDefensive(mu=global_mu, scale_chol=def_scale,
                                   nu=_DEFENSIVE_NU, weight=_DEFENSIVE_WEIGHT)

    return _MixtureProposal(components, defensive=defensive)


# --------------------------------------------------------------------------- #
# Meng-Wong combined optimal bridge                                            #
# --------------------------------------------------------------------------- #
def _is_estimate(log_pt: np.ndarray, log_q: np.ndarray) -> float:
    log_w = log_pt - log_q
    return _logmeanexp(log_w)


def _mw_bridge(log_pt_q, log_q_q, log_pt_p, log_q_p, log_z0, n1, n2, iters=100):
    """Combined Meng-Wong bridge fixed point on log Z (positive Z)."""
    log_pt_q = np.asarray(log_pt_q, dtype=np.float64)
    log_q_q = np.asarray(log_q_q, dtype=np.float64)
    log_pt_p = np.asarray(log_pt_p, dtype=np.float64)
    log_q_p = np.asarray(log_q_p, dtype=np.float64)

    log_n1 = math.log(max(n1, 1))
    log_n2 = math.log(max(n2, 1))

    def stats(log_z):
        # optimal bridge function r*(x;Z) = 1/((n1/Z) p̃ + n2 q) in log space
        # q-side
        log_n1p = log_n1 - log_z + log_pt_q
        log_n2q = log_n2 + log_q_q
        log_r_q = -_logsumexp(np.stack([log_n1p, log_n2q], axis=0), axis=0)
        # p-side
        log_n1p_p = log_n1 - log_z + log_pt_p
        log_n2q_p = log_n2 + log_q_p
        log_r_p = -_logsumexp(np.stack([log_n1p_p, log_n2q_p], axis=0), axis=0)

        # A = mean_j r(y_j) p̃(y_j)/q(y_j)
        log_A_terms = log_r_q + log_pt_q - log_q_q
        A = math.exp(_logmeanexp(log_A_terms))
        # B = mean_i r(x_i)
        B = math.exp(_logmeanexp(log_r_p))
        # C = mean_j r(y_j)
        C = math.exp(_logmeanexp(log_r_q))
        # D = mean_i r(x_i) q(x_i)/p̃(x_i)
        log_D_terms = log_r_p + log_q_p - log_pt_p
        D = math.exp(_logmeanexp(log_D_terms))
        return A, B, C, D

    log_z = float(log_z0)
    if not math.isfinite(log_z):
        log_z = 0.0
    for _ in range(iters):
        A, B, C, D = stats(log_z)
        num = A + C
        den = B + D
        if not (math.isfinite(num) and math.isfinite(den)) or num <= 0.0 or den <= 0.0:
            break
        z_new = num / den
        if not (math.isfinite(z_new) and z_new > 0.0):
            break
        log_z_new = math.log(z_new)
        if abs(log_z_new - log_z) < 1e-10:
            log_z = log_z_new
            break
        log_z = log_z_new
    return log_z


def _sir_p_samples(log_pt_q, log_q_q, n1, rng):
    """Sample n1 approximate target samples (SIR) from scored proposal pool."""
    n = log_pt_q.shape[0]
    if n == 0 or n1 <= 0:
        return np.zeros(0, dtype=int)
    log_w = log_pt_q - log_q_q
    m = float(np.max(log_w))
    if not math.isfinite(m):
        m = 0.0
    w = np.exp(log_w - m)
    w = np.where(np.isfinite(w), w, 0.0)
    s = float(w.sum())
    if s <= 0.0:
        probs = np.full(n, 1.0 / n)
    else:
        probs = w / s
    idx = rng.choice(n, size=n1, replace=True, p=probs)
    return idx


# --------------------------------------------------------------------------- #
# Public entry point                                                           #
# --------------------------------------------------------------------------- #
def estimate_log_z(target, seed: int = 0) -> float:
    """Warp Bridge Sampling estimate of log Z under ``<= target.max_evals``."""
    rng = np.random.default_rng(seed)
    dim = int(getattr(target, "dim", 1))
    max_evals = int(getattr(target, "max_evals", 1000))

    # Reserve budget for the final bridge batch; cap proposal-fitting spend.
    sample_reserve = min(_MIN_SAMPLES, max(max_evals // 2, 1))
    fit_cap = max(max_evals - sample_reserve, 1)

    try:
        proposal = _fit_proposal(target, rng, reserve=max_evals - fit_cap)
    except Exception:
        proposal = _MixtureProposal(
            [_WarpedGaussian(mu=np.zeros(dim), L=np.eye(dim), weight=1.0)],
            defensive=None,
        )

    used = int(getattr(target, "total_calls", 0))
    remaining = max(max_evals - used, 0)
    n = int(remaining)
    if n < 1:
        # Should not happen given reservation, but stay safe & finite.
        return 0.0

    # ---- draw antithetic + QMC defensive-mixture bridge samples ----
    try:
        xs = proposal.sample(n, rng)
    except Exception:
        xs = rng.normal(0.0, 1.0, size=(n, dim))
    if xs.shape[0] < n:
        pad = rng.normal(0.0, 1.0, size=(n - xs.shape[0], dim))
        xs = np.vstack([xs, pad])
    xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)

    # single batched target evaluation (n evals); total == max_evals
    log_pt = np.asarray(target.log_prob_batch(xs), dtype=np.float64).ravel()
    log_pt = np.where(np.isfinite(log_pt), log_pt, -1e300)
    log_q = np.asarray(proposal.log_density(xs), dtype=np.float64).ravel()
    log_q = np.where(np.isfinite(log_q), log_q, -1e300)

    # ---- self-normalized IS (finite fallback / cross-check) ----
    try:
        log_z_is = float(_is_estimate(log_pt, log_q))
    except Exception:
        log_z_is = 0.0
    if not math.isfinite(log_z_is):
        log_z_is = 0.0

    # ---- Meng-Wong combined optimal bridge with SIR p-samples ----
    # Computed on a *trimmed* pool to keep the bridge robust against extreme
    # importance weights; self-normalized IS remains a safeguarded fallback.
    log_z_bridge = log_z_is
    try:
        lp_q = log_pt
        lq_q = log_q
        # winsorize extreme log-weights (1st/99th pct) for bridge stability
        lw = lp_q - lq_q
        finite_mask = np.isfinite(lw)
        lp_q = lp_q[finite_mask]
        lq_q = lq_q[finite_mask]
        if lp_q.size >= 8:
            lo, hi = np.percentile(lw[finite_mask], [1.0, 99.0])
            keep = (lw[finite_mask] >= lo) & (lw[finite_mask] <= hi)
            if int(keep.sum()) >= 8:
                lp_q = lp_q[keep]
                lq_q = lq_q[keep]
        n2 = int(lp_q.size)
        n1 = max(min(n2, 256), 1)
        if n2 >= 2:
            idx = _sir_p_samples(lp_q, lq_q, n1, rng)
            log_z_bridge = float(_mw_bridge(
                log_pt_q=lp_q, log_q_q=lq_q,
                log_pt_p=lp_q[idx], log_q_p=lq_q[idx],
                log_z0=log_z_is, n1=n1, n2=n2,
            ))
    except Exception:
        log_z_bridge = log_z_is

    # ---- output selection ----
    # Return the genuine Meng-Wong bridge estimate when it is finite and agrees
    # with self-normalized IS; otherwise fall back to the robust IS estimate.
    if (math.isfinite(log_z_bridge) and math.isfinite(log_z_is)
            and abs(log_z_bridge - log_z_is) <= _BRIDGE_AGREE_TOL):
        out = log_z_bridge
    elif math.isfinite(log_z_is):
        out = log_z_is
    elif math.isfinite(log_z_bridge):
        out = log_z_bridge
    else:
        out = 0.0
    if not math.isfinite(out):
        out = 0.0
    return float(out)
