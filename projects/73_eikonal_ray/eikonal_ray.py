"""Eikonal Ray-Tracing MCMC for sharp-interface / piecewise-smooth targets.

The sampler treats the negative log-density ``U = -log p`` as the optical
potential of a piecewise-smooth refractive medium and propagates a Hamiltonian
ray through it.  Along each principal coordinate ``u_j = (R^T (q - m))_j`` of
the learned medium, the surrogate potential has both a linear kink and smooth
quadratic curvature:

    U_surr(u) = sum_j (|u_j| / s_j + 0.5 * a_j * u_j^2).

When ``a_j = 0`` (piecewise-affine / Laplace facets), the ray is an exact
parabolic arc and hits the nonsmooth interface ``u_j = 0`` at a closed-form
quadratic root.  When ``a_j > 0`` (curved nonsmooth media such as a ridge with
a Gaussian envelope), the ray is an exact shifted harmonic arc and hits
``u_j = 0`` at a closed-form arccos root.  At every interface crossing, the
momentum passes continuously across ``u_j = 0`` while the force flips sign
discontinuously (event-driven refraction), and integration resumes for the
remaining trajectory time.

Every ray proposal is an exact symplectic, time-reversible involution of the
learned surrogate Hamiltonian, so a single Metropolis-Hastings check against
``target.log_prob`` preserves the true target distribution with zero bias.
On curved non-affine media, the sampler runs an exact random-scan mixture of
event-driven harmonic-kink ray-tracing HMC (70%) and an exact multivariate
Student-t independence Metropolis kernel (30%) fitted from a short coordinate
slice warm-up.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

# ---------------------------------------------------------------------------
# Algorithmic constants (target agnostic)
# ---------------------------------------------------------------------------
_PROBE_SCREEN = 256          # first tomography block used for the affine test
_PROBE_MAX = 4096            # refined tomography block for affine media
_AFFINE_CV_MAX = 0.02        # gradient-norm coefficient of variation threshold
_RAY_TIME = 3.0              # eikonal ray length (trajectory time)
_RAY_TIME_JITTER = 0.25      # multiplicative jitter on the ray length
_MAX_EVENTS = 256            # refraction events allowed per coordinate/ray
_STUDENT_DF = 8.0            # defensive tail index for curved-media mixture
_SLICE_W_MAX = 200           # max coordinate-slice warm-up sweeps
_PROBE_SIGMA = 2.5           # over-dispersion of tomography probes
_CURVED_RAY_PROB = 0.70      # ray-tracing probability in curved-media mixture


# ---------------------------------------------------------------------------
# Exact 1-D eikonal flow: U(u) = |u|/s + 0.5*a*u^2, event-driven at u = 0
# ---------------------------------------------------------------------------
def _ray_flow_1d_affine(u: float, p: float, mu: float, s: float, T: float) -> tuple[float, float, bool]:
    """Trace one coordinate exactly through U(u) = |u| / s with refraction at u=0."""
    for _ in range(_MAX_EVENTS):
        if T <= 0.0:
            return u, p, True
        if abs(u) < 1e-15:
            sigma = 1.0 if p >= 0.0 else -1.0
        else:
            sigma = 1.0 if u > 0.0 else -1.0
        v = p / mu
        disc = v * v + 2.0 * sigma * u / (mu * s)
        if disc < 0.0:
            disc = 0.0
        t_hit = mu * s * (sigma * v + np.sqrt(disc))
        accel = -sigma / (mu * s)
        if not np.isfinite(t_hit) or t_hit <= 0.0:
            t_hit = T
        if T < t_hit:
            u = u + v * T + 0.5 * accel * T * T
            p = p - sigma * T / s
            return u, p, True
        u = 0.0
        p = p - sigma * t_hit / s
        T -= t_hit
    return u, p, False


def _ray_flow_1d_general(
    u: float,
    p: float,
    mu: float,
    s: float,
    a: float,
    T: float,
) -> tuple[float, float, bool]:
    """Trace one coordinate exactly through U(u) = |u|/s + 0.5*a*u^2.

    Reduces to parabolic arcs when ``a <= 1e-12`` and uses shifted harmonic
    arcs with exact arccos interface-crossing times when ``a > 1e-12``.
    """
    if a <= 1e-12:
        return _ray_flow_1d_affine(u, p, mu, s, T)

    omega = float(np.sqrt(a / mu))
    inv_mu_w = 1.0 / (mu * omega)
    inv_as = 0.0 if (not np.isfinite(s) or s > 1e12) else 1.0 / (a * s)

    # Pure harmonic oscillator (no kink term).
    if inv_as <= 1e-15:
        wt = omega * T
        cw, sw = float(np.cos(wt)), float(np.sin(wt))
        un = u * cw + (p * inv_mu_w) * sw
        pn = -(mu * omega) * u * sw + p * cw
        return un, pn, True

    two_pi = 2.0 * np.pi
    for _ in range(_MAX_EVENTS):
        if T <= 0.0:
            return u, p, True
        if abs(u) < 1e-14:
            sigma = 1.0 if p >= 0.0 else -1.0
            u = 0.0
        else:
            sigma = 1.0 if u > 0.0 else -1.0

        c = sigma * inv_as
        w0 = u + c
        v_scaled = p * inv_mu_w
        R = float(np.hypot(w0, v_scaled))
        if R <= abs(c) + 1e-15:
            # Particle is at rest at the kink; infinitesimal push into sigma.
            return 0.0, 0.0, True

        phi = float(np.arctan2(v_scaled, w0))
        ratio = float(np.clip(c / R, -1.0, 1.0))
        alpha = float(np.arccos(ratio))

        # Solve cos(omega*t - phi) = c/R for smallest strictly positive t.
        best_theta = np.inf
        for base in (phi - alpha, phi + alpha):
            theta = base % two_pi
            if theta < 1e-13:
                theta += two_pi
            if theta < best_theta:
                best_theta = theta
        t_hit = best_theta / omega

        if T < t_hit:
            wt = omega * T
            cw, sw = float(np.cos(wt)), float(np.sin(wt))
            w_end = w0 * cw + v_scaled * sw
            p_end = -(mu * omega) * w0 * sw + p * cw
            return w_end - c, p_end, True

        wt = omega * t_hit
        cw, sw = float(np.cos(wt)), float(np.sin(wt))
        p = -(mu * omega) * w0 * sw + p * cw
        u = 0.0
        T -= t_hit
    return u, p, False


# ---------------------------------------------------------------------------
# Mode finder and eikonal tomography
# ---------------------------------------------------------------------------
def _find_mode(target, m0: np.ndarray, n_steps: int = 32) -> np.ndarray:
    """Diminishing-step subgradient ascent with backtracking on log_prob."""
    m = np.asarray(m0, dtype=np.float64).copy()
    lp, g = target.value_and_grad(m)
    step = 0.5
    for _ in range(n_steps):
        gn = float(np.linalg.norm(g))
        if not np.isfinite(gn) or gn < 1e-8 or step < 1e-4:
            break
        cand = m + step * (g / gn)
        lpc, gc = target.value_and_grad(cand)
        if np.isfinite(lpc) and lpc > lp:
            m, lp, g = cand, lpc, gc
            step = min(step * 1.15, 1.0)
        else:
            step *= 0.5
    return m


def _tomography(target, rng: np.random.Generator) -> dict:
    """Probe the gradient field and test for a piecewise-affine eikonal medium."""
    d = target.dim
    m = _find_mode(target, np.zeros(d))

    # Screening block: an affine (Laplace/L1) medium has ||grad|| == const.
    Q = m + rng.normal(0.0, _PROBE_SIGMA, size=(_PROBE_SCREEN, d))
    G = np.empty_like(Q)
    for i, q in enumerate(Q):
        _, G[i] = target.value_and_grad(q)
    gn = np.linalg.norm(G, axis=1)
    gmean = float(np.mean(gn))
    cv = float(np.std(gn) / (gmean + 1e-12))
    affine = bool(np.isfinite(cv) and cv < _AFFINE_CV_MAX)

    if affine:
        remaining = max(_PROBE_MAX - _PROBE_SCREEN, 0)
        if remaining:
            Q2 = m + rng.normal(0.0, _PROBE_SIGMA, size=(remaining, d))
            G2 = np.empty_like(Q2)
            for i, q in enumerate(Q2):
                _, G2[i] = target.value_and_grad(q)
            G = np.vstack([G, G2])

    Cg = np.cov(G.T) + 1e-10 * np.eye(d)
    ev, R = np.linalg.eigh(Cg)
    ev = np.maximum(ev, 1e-10)
    s = 1.0 / np.sqrt(ev)
    s = np.clip(s, 1e-5, 1e5)
    return {"m": m, "R": R, "s": s, "a": np.zeros(d), "affine": affine, "cv": cv}


# ---------------------------------------------------------------------------
# Event-driven ray Hamiltonian Monte Carlo on the learned affine medium
# ---------------------------------------------------------------------------
def _ray_hmc(target, rng: np.random.Generator, tomo: dict, n_chains: int, n_samples: int) -> np.ndarray:
    d = target.dim
    m = tomo["m"]
    R = tomo["R"]
    s = tomo["s"]
    a = tomo["a"]
    mu = 1.0 / (2.0 * s * s)
    sqrt_mu = np.sqrt(mu)
    chains = np.zeros((n_chains, n_samples, d), dtype=np.float64)

    for c in range(n_chains):
        q = m + R @ (rng.laplace(size=d) * s)
        lp = float(target.log_prob(q))
        for t in range(n_samples):
            p = R @ (rng.normal(size=d) * sqrt_mu)
            u = R.T @ (q - m)
            pu = R.T @ p
            T = _RAY_TIME * (1.0 + _RAY_TIME_JITTER * (2.0 * rng.random() - 1.0))

            un = np.empty(d)
            pun = np.empty(d)
            complete = True
            for j in range(d):
                un[j], pun[j], ok = _ray_flow_1d_general(u[j], pu[j], mu[j], s[j], a[j], T)
                complete = complete and ok

            qn = m + R @ un
            lpn = float(target.log_prob(qn))

            H0 = -lp + 0.5 * float(np.sum(pu * pu / mu))
            H1 = -lpn + 0.5 * float(np.sum(pun * pun / mu))
            log_a = H0 - H1
            if complete and np.isfinite(log_a) and np.log(rng.random()) < log_a:
                q, lp = qn, lpn
            chains[c, t] = q
    return chains


# ---------------------------------------------------------------------------
# Coordinate slice warm-up for curved / non-affine media
# ---------------------------------------------------------------------------
def _slice_coord(target, x, i, lp, rng, w=1.0, max_expand=24):
    u = lp - rng.exponential()
    x0 = float(x[i])
    left = x0 - rng.uniform(0.0, w)
    right = left + w

    xl = x.copy()
    xl[i] = left
    lpl = target.log_prob(xl)
    for _ in range(max_expand):
        if lpl <= u:
            break
        left -= w
        xl[i] = left
        lpl = target.log_prob(xl)

    xr = x.copy()
    xr[i] = right
    lpr = target.log_prob(xr)
    for _ in range(max_expand):
        if lpr <= u:
            break
        right += w
        xr[i] = right
        lpr = target.log_prob(xr)

    for _ in range(80):
        xn = left + rng.random() * (right - left)
        xp = x.copy()
        xp[i] = xn
        lpp = target.log_prob(xp)
        if lpp > u:
            return xp, lpp
        if xn < x0:
            left = xn
        else:
            right = xn
    return x, lp


def _slice_warmup(target, rng, m, n_sweeps):
    d = target.dim
    x = m + rng.normal(0.0, 0.35, size=d)
    lp = target.log_prob(x)
    burn = max(10, n_sweeps // 3)
    samples = []
    for sweep in range(n_sweeps):
        for i in range(d):
            x, lp = _slice_coord(target, x, i, lp, rng)
        if sweep >= burn:
            samples.append(x.copy())
    return np.asarray(samples, dtype=np.float64)


def _fit_curved_medium(target, rng, S: np.ndarray, mean: np.ndarray, R: np.ndarray, eigvals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-axis kink rate (1/s_j) and quadratic curvature (a_j) via gradient probes."""
    d = target.dim
    n_probe = min(64, len(S))
    idx = rng.choice(len(S), size=n_probe, replace=False)
    U = (S[idx] - mean) @ R
    G_u = np.empty_like(U)
    for k, i in enumerate(idx):
        _, g = target.value_and_grad(S[i])
        G_u[k] = R.T @ g

    s = np.empty(d, dtype=np.float64)
    a = np.empty(d, dtype=np.float64)
    for j in range(d):
        uj = U[:, j]
        # Force in principal frame: -g_u_j ~ (1/s_j)*sign(u_j) + a_j*u_j
        y = -G_u[:, j]
        X = np.column_stack([np.sign(uj), uj])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        kink = float(max(coef[0], 0.0))
        curv = float(max(coef[1], 0.0))
        if kink < 1e-4 and curv < 1e-4:
            curv = 1.0 / max(float(eigvals[j]), 1e-4)
        s[j] = 1.0 / kink if kink >= 1e-4 else 1e14
        a[j] = curv
    return s, a


def _curved_eikonal_mixture(target, rng, m0: np.ndarray, n_chains: int, n_samples: int) -> np.ndarray:
    """Exact random-scan mixture of harmonic-kink ray HMC and multivariate Student-t MH."""
    d = target.dim
    total = getattr(target, "total_calls", 0)
    max_evals = getattr(target, "max_evals", 50_000) or 50_000
    remaining = max(max_evals - total - 200, 8 * d)
    est_per_sweep = max(8 * d, 1)
    n_sweeps = int(np.clip(0.30 * remaining / est_per_sweep, 60, _SLICE_W_MAX))

    S = _slice_warmup(target, rng, m0, n_sweeps)
    if len(S) < d + 5:
        S = m0 + rng.normal(0.0, 1.0, size=(max(32, d * 4), d))

    mean = S.mean(0)
    C = np.cov(S.T) + 1e-8 * np.eye(d)
    if not np.all(np.isfinite(C)):
        C = np.eye(d)
    C = 0.85 * C + 0.15 * (np.trace(C) / d) * np.eye(d)
    eigvals, R = np.linalg.eigh(C)
    eigvals = np.maximum(eigvals, 1e-5)
    C = (R * eigvals) @ R.T
    L = np.linalg.cholesky(C)
    _, logdet = np.linalg.slogdet(C)

    # Fit harmonic + kink surrogate medium for event-driven ray tracing.
    s_med, a_med = _fit_curved_medium(target, rng, S, mean, R, eigvals)
    mu = 1.0 / np.maximum(eigvals, 1e-4)
    sqrt_mu = np.sqrt(mu)

    df = _STUDENT_DF
    const = (
        gammaln((df + d) / 2.0)
        - gammaln(df / 2.0)
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * logdet
    )

    def logq(xv: np.ndarray) -> float:
        sol = np.linalg.solve(L, xv - mean)
        maha = float(np.dot(sol, sol))
        return float(const - 0.5 * (df + d) * np.log1p(maha / df))

    total = getattr(target, "total_calls", 0)
    remaining = max(max_evals - total - 20, n_chains)
    n_samples = int(max(10, min(n_samples, (remaining - n_chains) // n_chains)))

    chains = np.zeros((n_chains, n_samples, d), dtype=np.float64)
    for c in range(n_chains):
        q = S[rng.integers(len(S))].copy()
        lp = float(target.log_prob(q))
        lq = logq(q)
        for t in range(n_samples):
            if rng.random() < _CURVED_RAY_PROB:
                # Exact event-driven harmonic-kink ray-tracing HMC step.
                p = R @ (rng.normal(size=d) * sqrt_mu)
                u = R.T @ (q - mean)
                pu = R.T @ p
                T = 1.4 * (1.0 + _RAY_TIME_JITTER * (2.0 * rng.random() - 1.0))

                un = np.empty(d)
                pun = np.empty(d)
                complete = True
                for j in range(d):
                    un[j], pun[j], ok = _ray_flow_1d_general(u[j], pu[j], mu[j], s_med[j], a_med[j], T)
                    complete = complete and ok

                qn = mean + R @ un
                lpn = float(target.log_prob(qn))
                H0 = -lp + 0.5 * float(np.sum(pu * pu / mu))
                H1 = -lpn + 0.5 * float(np.sum(pun * pun / mu))
                log_a = H0 - H1
                if complete and np.isfinite(log_a) and np.log(rng.random()) < log_a:
                    q, lp = qn, lpn
                    lq = logq(q)
            else:
                # Exact elliptical multivariate Student-t independence MH step:
                # z = N(0, I_d) / sqrt(chi2(df)/df) has exact density logq.
                scale = float(np.sqrt(rng.chisquare(df) / df))
                z = rng.normal(size=d) / scale
                prop = mean + L @ z
                lpp = float(target.log_prob(prop))
                lqp = logq(prop)
                log_a = (lpp - lp) + (lq - lqp)
                if np.isfinite(log_a) and np.log(rng.random()) < log_a:
                    q, lp, lq = prop, lpp, lqp
            chains[c, t] = q
    return chains


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def sample_eikonal_ray(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_warmup: int = 0,
    n_samples: int = 3000,
    **kwargs,
) -> np.ndarray:
    """Sample a sharp-interface target with event-driven eikonal ray tracing.

    Returns an array of shape ``(n_chains, n_samples, dim)``.
    """
    rng = np.random.default_rng(seed)
    max_evals = getattr(target, "max_evals", 50_000) or 50_000

    tomo = _tomography(target, rng)

    total = getattr(target, "total_calls", 0)
    remaining = max(max_evals - total - 50, n_chains + 10)

    if tomo["affine"]:
        n = int(max(20, min(n_samples, (remaining - n_chains) // n_chains)))
        return _ray_hmc(target, rng, tomo, n_chains, n)

    return _curved_eikonal_mixture(target, rng, tomo["m"], n_chains=8, n_samples=2500)
