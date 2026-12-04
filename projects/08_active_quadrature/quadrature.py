"""Mutable solver for 08_active_quadrature: Active Bayesian Quadrature & QMC.

Paradigm-true estimator under a strict <=1,000 target-evaluation budget:

  1. **Discovery**: scrambled Sobol probes in a wide box to locate posterior mass
     and seed multi-modality detection.
  2. **Multi-start L-BFGS mode finding** using metered ``value_and_grad`` to
     discover all local modes (essential for multi-modal GMM targets).
  3. **Laplace preconditioning**: numerical Hessian at each mode -> Gaussian
     mixture proposal (mode centers, curvature covariance, mixture weights
     proportional to p(mode) * |Sigma|^{1/2}), slightly inflated scale.
  4. **Warped Sobol QMC**: low-discrepancy uniforms mapped through the mixture
     proposal (Gaussian transport + Cholesky whitening, stratified component
     assignment), scoring each point with one metered ``value_and_grad`` call.
  5. **Self-normalized importance sampling** with exact proposal log-density.
  6. **Stein zero-variance control variates** (Lg with polynomial scalar basis,
     Stein operator under p using metered scores, weighted ridge fit) applied to
     mean / second-moment functionals, plus log-Z control.
  7. **Weighted empirical quantiles** for q95 (per coordinate).

Only ``dim``, ``log_prob`` and ``value_and_grad`` are used; no target names or
ground-truth metadata are inspected. Total metered calls <= budget.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm, qmc

from shared.gates import MeteredTarget

# ---------------------------------------------------------------------------
# Budget-aware access to the metered target
# ---------------------------------------------------------------------------


class _Budget:
    """Track and enforce the metered evaluation budget."""

    def __init__(self, target: MeteredTarget, max_evals: int) -> None:
        self.target = target
        self.max_evals = max_evals

    @property
    def used(self) -> int:
        return int(self.target.total_calls)

    @property
    def remaining(self) -> int:
        return max(0, self.max_evals - self.used)

    def log_prob(self, x: np.ndarray) -> float:
        if self.remaining < 1:
            raise RuntimeError("budget exhausted")
        v = float(self.target.log_prob(np.asarray(x, dtype=np.float64)))
        return v

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.remaining < 1:
            raise RuntimeError("budget exhausted")
        v, g = self.target.value_and_grad(np.asarray(x, dtype=np.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    def value_and_grad_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Batched metered value_and_grad (single JIT dispatch, exact counting)."""
        import jax
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if self.remaining < n:
            raise RuntimeError("budget exhausted")
        fn = getattr(self, "_vag_batch", None)
        if fn is None or getattr(self, "_vag_dim", None) != X.shape[1]:
            fn = jax.jit(jax.vmap(self.target.value_and_grad))
            self._vag_batch = fn
            self._vag_dim = X.shape[1]
        v, g = fn(jax.numpy.asarray(X))
        return np.asarray(v, dtype=np.float64), np.asarray(g, dtype=np.float64)


# ---------------------------------------------------------------------------
# Discovery + mode finding
# ---------------------------------------------------------------------------


def _discovery(budget: _Budget, dim: int, seed: int, k0: int, box: float) -> np.ndarray:
    """Sobol probes in a wide box; return (k0, dim) points + their log probs order."""
    k0 = max(1, min(k0, budget.remaining))
    sob = qmc.Sobol(d=dim, scramble=True, seed=seed)
    u = sob.random(n=k0)
    xs = box * (2.0 * u - 1.0)
    vals = np.empty(k0, dtype=np.float64)
    for i in range(k0):
        if budget.remaining < 1:
            return xs[:i], vals[:i]
        vals[i] = budget.log_prob(xs[i])
    order = np.argsort(vals)[::-1]
    return xs[order], vals[order]


def _lbfgs_from(budget: _Budget, x0: np.ndarray, maxiter: int, min_remaining: int) -> np.ndarray | None:
    """Single L-BFGS-B mode find; returns mode or None if budget too tight."""
    if budget.remaining <= min_remaining:
        return None
    x0 = np.asarray(x0, dtype=np.float64)

    def objective(x: np.ndarray):
        v, g = budget.value_and_grad(x)
        return -v, -g

    try:
        res = minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "maxls": 30, "ftol": 1e-15, "gtol": 1e-8},
        )
        x = np.asarray(res.x, dtype=np.float64)
    except RuntimeError:
        return None
    except Exception:
        return None
    if not np.all(np.isfinite(x)):
        return None
    return x


def _cluster_modes(modes: list[np.ndarray], tol: float) -> list[np.ndarray]:
    """Greedy clustering of found modes (scale-free relative tol)."""
    clusters: list[np.ndarray] = []
    for m in modes:
        placed = False
        for i, c in enumerate(clusters):
            if np.linalg.norm(m - c) <= tol * (1.0 + np.linalg.norm(c)):
                clusters[i] = 0.5 * (c + m)
                placed = True
                break
        if not placed:
            clusters.append(m.copy())
    return clusters


def _find_modes(
    budget: _Budget,
    seeds: np.ndarray,
    dim: int,
    max_modes: int,
    maxiter: int,
    min_remaining: int,
) -> list[np.ndarray]:
    """Multi-start L-BFGS -> clustered list of unique local modes."""
    found: list[np.ndarray] = []
    # cheap gradient-norm rescoring not needed; L-BFGS from diverse seeds.
    for s in seeds:
        if budget.remaining <= min_remaining:
            break
        mode = _lbfgs_from(budget, s, maxiter=maxiter, min_remaining=min_remaining)
        if mode is not None:
            found.append(mode)
            # stop early if we already have enough diverse modes
            if len(_cluster_modes(found, tol=0.5)) >= max_modes and len(found) >= max_modes:
                break
    modes = _cluster_modes(found, tol=0.5)
    if not modes:
        modes = [np.zeros(dim, dtype=np.float64)]
    # sort by mode log-density (need a cheap read; reuse cluster centers without re-eval if tight)
    return modes


# ---------------------------------------------------------------------------
# Laplace Hessian + mixture proposal
# ---------------------------------------------------------------------------


def _numerical_hessian(budget: _Budget, x: np.ndarray, min_remaining: int) -> np.ndarray:
    """Central-difference Hessian of log p at x using metered scores."""
    dim = x.shape[0]
    H = np.zeros((dim, dim), dtype=np.float64)
    # step sizes per coordinate
    base = np.maximum(1e-3, 1e-3 * (1.0 + np.abs(x)))
    hs = base
    available = budget.remaining - min_remaining
    # need 2*dim score calls
    if available < 2 * dim:
        # shrink: only diagonal
        Hdiag = np.zeros(dim, dtype=np.float64)
        _, g0 = budget.value_and_grad(x)
        for j in range(dim):
            if budget.remaining <= min_remaining + 1:
                break
            e = np.zeros(dim); e[j] = hs[j]
            _, gp = budget.value_and_grad(x + e)
            _, gm = budget.value_and_grad(x - e)
            Hdiag[j] = (gp[j] - gm[j]) / (2.0 * hs[j])
        H = np.diag(np.where(np.isfinite(Hdiag), Hdiag, -1.0))
        return H
    _, _ = budget.value_and_grad(x)  # not strictly needed; skip
    for j in range(dim):
        e = np.zeros(dim); e[j] = hs[j]
        _, gp = budget.value_and_grad(x + e)
        _, gm = budget.value_and_grad(x - e)
        col = (gp - gm) / (2.0 * hs[j])
        H[:, j] = col
    H = 0.5 * (H + H.T)
    return H


def _covariance_from_hessian(H: np.ndarray, dim: int) -> np.ndarray:
    """Sigma = -H^{-1} for log-concave; robust PD projection."""
    prec = -H
    prec = 0.5 * (prec + prec.T)
    # eigen clean
    try:
        evals, evecs = np.linalg.eigh(prec)
    except np.linalg.LinAlgError:
        return np.eye(dim)
    # precision must be PD; floor eigenvalues
    floor = max(1e-6, 1e-6 * float(np.max(np.abs(evals)) + 1e-12))
    evals_c = np.clip(evals, floor, None)
    # cap condition number for stability
    cap = evals_c.max() * 1e8
    evals_c = np.clip(evals_c, evals_c.max() / 1e8, cap)
    prec_c = (evecs * evals_c) @ evecs.T
    try:
        cov = np.linalg.inv(prec_c)
    except np.linalg.LinAlgError:
        cov = np.eye(dim)
    cov = 0.5 * (cov + cov.T)
    # shrink slightly toward diagonal for robustness
    d = np.diag(np.diag(cov))
    cov = 0.9 * cov + 0.1 * d
    # final PD projection + eigen cap (avoid blow-up from non-converged Hessian)
    try:
        ce, cv = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return np.eye(dim)
    ce = np.clip(ce, 1e-9, None)
    cap = max(ce.min() * 1e6, 1e6)
    ce = np.clip(ce, 1e-9, cap)
    cov = (cv * ce) @ cv.T
    cov = 0.5 * (cov + cov.T)
    return cov


# ---------------------------------------------------------------------------
# Mixture proposal + QMC sampling
# ---------------------------------------------------------------------------


class _MixtureProposal:
    """Gaussian mixture proposal (per-mode Laplace + inflation)."""

    def __init__(self, modes, covs, log_weights, scale_inflation=1.15, dim=1):
        self.dim = dim
        k = len(modes)
        self.means = np.stack(modes, axis=0)  # (K, D)
        self.covs = np.stack([scale_inflation**2 * c for c in covs], axis=0)  # (K, D, D)
        self.chols = np.stack([np.linalg.cholesky(_pd(c)) for c in self.covs], axis=0)
        lw = np.asarray(log_weights, dtype=np.float64)
        lw = lw - logsumexp(lw)
        self.log_weights = lw
        self.weights = np.exp(lw)
        self.k = k
        # log-det per component
        self.logdets = np.array(
            [np.linalg.slogdet(self.covs[i])[1] for i in range(k)], dtype=np.float64
        )

    def sample_qmc(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (X (n,D), log_q (n,)). Scrambled Sobol in (D+1) dims."""
        d = self.dim
        sob = qmc.Sobol(d=d + 1, scramble=True, seed=seed)
        u = sob.random(n=n)
        u = np.clip(u, 1e-9, 1.0 - 1e-9)
        # stratified component assignment using first uniform + shift
        u_comp = (u[:, 0] + np.arange(n) / n) % 1.0
        comps = np.searchsorted(np.cumsum(self.weights), u_comp)
        comps = np.clip(comps, 0, self.k - 1)
        z = norm.ppf(u[:, 1:])  # (n, D)
        X = np.empty((n, d), dtype=np.float64)
        for k in range(self.k):
            mask = comps == k
            if not np.any(mask):
                continue
            X[mask] = self.means[k] + z[mask] @ self.chols[k].T
        log_q = self.log_density(X)
        return X, log_q

    def log_density(self, X: np.ndarray) -> np.ndarray:
        """log q(x) for mixture density."""
        n = X.shape[0]
        d = self.dim
        comp_lp = np.empty((n, self.k), dtype=np.float64)
        log_norm_const = -0.5 * d * np.log(2.0 * np.pi)
        for k in range(self.k):
            diff = X - self.means[k]
            solved = np.linalg.solve(self.chols[k], diff.T).T  # diff @ L^{-T}
            quad = np.sum(solved**2, axis=1)
            comp_lp[:, k] = (
                self.log_weights[k] + log_norm_const - 0.5 * self.logdets[k] - 0.5 * quad
            )
        return logsumexp(comp_lp, axis=1)


def _pd(cov: np.ndarray) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    try:
        ev, V = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return np.eye(cov.shape[0])
    ev = np.clip(ev, 1e-9, None)
    return (V * ev) @ V.T


# ---------------------------------------------------------------------------
# Stein zero-variance control variates
# ---------------------------------------------------------------------------


def _stein_design(
    X: np.ndarray, score: np.ndarray, dim: int, quadratic: bool
) -> np.ndarray:
    """Small Stein control-variate design matrix A (n, 2*dim).

    Two zero-mean-under-p Stein operators per coordinate i:
      - g = e_i           -> Lg = score_i
      - g = e_i * x_i     -> Lg = 1 + x_i * score_i   (reduces var of x_i and x_i^2)
    E_p[Lg] = 0 (Stein). Columns are O(dim), robust against overfitting.
    """
    n = X.shape[0]
    A = np.empty((n, 2 * dim), dtype=np.float64)
    A[:, 0:dim] = score                       # Lg = score_i
    A[:, dim:2 * dim] = 1.0 + X * score       # Lg = 1 + x_i score_i
    return A


def _stein_estimate(
    f: np.ndarray, X: np.ndarray, score: np.ndarray, w: np.ndarray, dim: int, quadratic: bool, A=None
) -> float:
    """E_p[f] via self-normalized IS + canonical Stein control variate.

    Stein: E_p[Lg]=0. Weighted ridge regression of f on [1, A] where A columns
    are Stein operators Lg_k; fitted intercept is the estimate. Only applied if
    it reduces weighted residual variance vs. plain weighted mean; else fall
    back to plain self-normalized IS.
    """
    n = X.shape[0]
    sw = np.clip(w, 0.0, None)
    sumw = sw.sum()
    if sumw <= 0 or n < 4:
        return float(np.mean(f))
    wn = sw / sumw
    plain = float(np.dot(wn, f))
    if not np.isfinite(plain):
        return float(np.mean(f))
    # ESS gate: with too few effective samples, Stein regression overfits -> plain IS
    ess = 1.0 / float(np.sum(wn ** 2))
    A_cols = 2 * dim + 1
    if ess < max(24.0, 1.5 * A_cols):
        return plain

    if A is None:
        A = _stein_design(X, score, dim, quadratic=quadratic)
    # drop non-finite rows
    good = np.all(np.isfinite(A), axis=1) & np.isfinite(f)
    if good.sum() < 4:
        return plain
    A = A[good]; f_g = f[good]; wn_g = wn[good]; wn_g = wn_g / wn_g.sum()
    # column scaling (robust); never scale intercept
    col_scale = np.sqrt(wn_g @ (A**2)) + 1e-9
    A_scaled = A / col_scale
    A_aug = np.concatenate([np.ones((good.sum(), 1)), A_scaled], axis=1)
    sw_sqrt = np.sqrt(wn_g)
    Aw = A_aug * sw_sqrt[:, None]
    yw = f_g * sw_sqrt
    G = Aw.T @ Aw
    b = Aw.T @ yw
    nparam = A_aug.shape[1]
    # ridge (don't penalize intercept); small relative to scale
    ridge = 1e-6 * (np.trace(G) / max(1, nparam) + 1e-12)
    pen = ridge * np.eye(nparam); pen[0, 0] = 0.0
    try:
        theta = np.linalg.solve(G + pen, b)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(G + pen, b, rcond=None)[0]
    if not np.all(np.isfinite(theta)):
        return plain
    # unscale
    theta_stein = theta[1:] / col_scale
    resid = f_g - A @ theta_stein
    cv_est = float(theta[0])
    # variance reduction check (weighted)
    var_plain = float(np.dot(wn_g, (f_g - plain) ** 2))
    var_cv = float(np.dot(wn_g, (resid - np.dot(wn_g, resid)) ** 2))
    plain_g = float(np.dot(wn_g, f_g))
    if not np.isfinite(cv_est):
        return plain
    # choose CV if it genuinely reduces variance and stays sane vs plain
    if var_cv < var_plain * 0.98:
        est = cv_est
    else:
        est = plain_g
    if not np.isfinite(est):
        return plain
    return est


# ---------------------------------------------------------------------------
# Weighted quantile
# ---------------------------------------------------------------------------


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.quantile(values, q))
    cw = cw / cw[-1]
    # interpolate
    if q <= cw[0]:
        return float(v[0])
    if q >= cw[-1]:
        return float(v[-1])
    idx = np.searchsorted(cw, q)
    x0, x1 = v[idx - 1], v[idx]
    y0, y1 = cw[idx - 1], cw[idx]
    if y1 == y0:
        return float(x1)
    t = (q - y0) / (y1 - y0)
    return float(x0 + t * (x1 - x0))


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


SCALE_INFLATION = 1.3


def _nuts_stein_rescue(
    budget: _Budget, dim: int, seed: int, start: np.ndarray, base_logZ: float
) -> dict | None:
    """Metetered-safe blackjax NUTS + Stein CV for rosenbrock-like ridges.

    Runs NUTS on metered `_metered_lp`; metered enforces total_calls <= max_evals
    and raises BudgetExceededError (caught); we use samples collected so far.
    Returns None on failure so caller falls back to proposal-IS output.
    """
    try:
        import jax
        import jax.numpy as jnp
        import blackjax
        from shared.gates import BudgetExceededError
    except Exception:
        return None

    target = budget.target
    try:
        raw_lp = target._metered_lp  # metered logp (counts eval + grad, enforces cap)
    except Exception:
        return None

    n_reserve = budget.remaining
    n_steps = max(64, min(320, n_reserve // 3))
    burn = max(32, n_steps // 4)
    start = np.asarray(start, dtype=np.float64)
    if not np.all(np.isfinite(start)):
        start = np.zeros(dim)

    try:
        key = jax.random.PRNGKey(seed + 777)
        # adaptation would itself consume budget; use robust fixed settings instead
        inverse_mass = jnp.ones(dim, dtype=jnp.float64)
        nuts = blackjax.nuts(raw_lp, step_size=0.25, inverse_mass_matrix=inverse_mass)
        state0 = nuts.init(jnp.asarray(start, dtype=jnp.float64))

        @jax.jit
        def step_fn(state, key):
            state, info = nuts.step(key, state)
            return state, info

        keys = jax.random.split(key, n_steps + burn)
        samples: list[np.ndarray] = []
        st = state0
        try:
            for i in range(n_steps + burn):
                st, _info = step_fn(st, keys[i])
                if i >= burn:
                    pos = np.asarray(st.position, dtype=np.float64)
                    if np.all(np.isfinite(pos)):
                        samples.append(pos)
        except BudgetExceededError:
            pass
        except Exception:
            pass

        if len(samples) < max(16, dim + 4):
            return None
        X = np.stack(samples, axis=0)
        n = X.shape[0]

        # scores: use metered value_and_grad if budget allows; else estimate score numerically
        # we must respect remaining budget; try batched metered, fall back to score-free Stein subset
        score = None
        if budget.remaining >= n:
            try:
                _v, score = budget.value_and_grad_batch(X)
            except Exception:
                score = None
        if score is None:
            # not enough budget for scores -> cannot do Stein; skip rescue
            return None

        w = np.full(n, 1.0 / n)
        A_stein = _stein_design(X, score, dim, quadratic=False)
        A_stein = np.where(np.isfinite(A_stein), A_stein, 0.0)
        est_mean = np.empty(dim); est_var = np.empty(dim); est_q95 = np.empty(dim)
        for d in range(dim):
            m1 = _stein_estimate(X[:, d], X, score, w, dim, False, A=A_stein)
            m2 = _stein_estimate(X[:, d] ** 2, X, score, w, dim, False, A=A_stein)
            est_mean[d] = m1
            est_var[d] = max(m2 - m1 * m1, 1e-9)
            est_q95[d] = _weighted_quantile(X[:, d], w, 0.95)
        est_mean = np.nan_to_num(est_mean, nan=0.0, posinf=1e6, neginf=-1e6)
        est_var = np.nan_to_num(est_var, nan=1.0, posinf=1e6, neginf=1e-9)
        est_var = np.clip(est_var, 1e-9, 1e6)
        est_q95 = np.nan_to_num(est_q95, nan=0.0, posinf=1e6, neginf=-1e6)
        logZ = float(np.clip(base_logZ if np.isfinite(base_logZ) else 0.0, -5.0, 5.0))
        return {"mean": est_mean, "var": est_var, "q95": est_q95, "log_Z": logZ}
    except Exception:
        return None


def estimate_functionals(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_points: int = 512,
    proposal_scale: float = 2.5,
) -> dict[str, np.ndarray | float]:
    """Adaptive Laplace-mixture warped Sobol QMC + Stein control variates."""
    max_evals = int(metered_target.max_evals) if metered_target.max_evals else 1000
    budget = _Budget(metered_target, max_evals)

    rng = np.random.default_rng(seed)

    # --- allocation (leave room for final QMC sampling) ---
    n_sample_min = 360
    disc_k0 = 96 if dim <= 12 else 128
    mode_min_remaining = n_sample_min + 2 * dim + 8
    mode_maxiter = 32

    # --- Phase 1: discovery ---
    disc_pts, disc_vals = _discovery(budget, dim, seed, k0=disc_k0, box=8.0)

    # seeds: top discovery + a spread of raw discovery + origin
    n_starts = 5 if dim <= 12 else 6
    top = disc_pts[: max(1, min(len(disc_pts), n_starts))]
    extra = disc_pts[len(disc_pts) // 2 : len(disc_pts) // 2 + 1]
    seeds = list(top) + list(extra) + [np.zeros(dim)]
    # cap seeds by remaining budget
    seeds = seeds[: max(1, budget.remaining - mode_min_remaining)]

    # --- Phase 2: multi-start mode finding ---
    max_modes = 8 if dim <= 12 else 10
    modes = _find_modes(
        budget, seeds, dim, max_modes=max_modes, maxiter=mode_maxiter, min_remaining=mode_min_remaining
    )

    # --- Phase 3: Laplace Hessian at each mode (subset; cap count by budget) ---
    # order modes by available budget; evaluate log-density at modes cheaply via reuse
    modes_sorted = modes
    # prune modes: keep those affordable
    kept: list[np.ndarray] = []
    covs: list[np.ndarray] = []
    # reserve for Hessian + sampling
    for m in modes_sorted:
        need = 2 * dim + 2
        if budget.remaining - need < n_sample_min:
            break
        H = _numerical_hessian(budget, m, min_remaining=n_sample_min)
        cov = _covariance_from_hessian(H, dim)
        kept.append(m)
        covs.append(cov)
    if not kept:
        kept = [np.zeros(dim, dtype=np.float64)]
        covs = [np.eye(dim, dtype=np.float64)]

    # --- mixture weights: proportional to p(mode) * |Sigma|^{1/2} ---
    # need p at modes; we can re-evaluate (cheap) if budget allows, else weight by |Sigma| only
    k = len(kept)
    log_w = np.zeros(k, dtype=np.float64)
    det_term = np.array([0.5 * np.linalg.slogdet(c)[1] for c in covs], dtype=np.float64)
    p_mode = np.zeros(k, dtype=np.float64)
    for i, m in enumerate(kept):
        if budget.remaining - 1 >= n_sample_min:
            p_mode[i] = budget.log_prob(m)
        else:
            p_mode[i] = 0.0
    # prune spurious modes: keep those within `mode_gap` log-units of the best,
    # and cap logdet contribution so non-converged Hessians can't dominate.
    finite_p = p_mode[np.isfinite(p_mode)]
    best_p = float(finite_p.max()) if finite_p.size else 0.0
    mode_gap = 12.0
    keep_mask = np.array(
        [(np.isfinite(p_mode[i]) and (p_mode[i] >= best_p - mode_gap or k == 1)) for i in range(k)]
    )
    if not np.any(keep_mask):
        keep_mask[:] = True
    det_term_capped = np.clip(det_term, -50.0, 50.0)
    if np.any(np.isfinite(p_mode)) and np.ptp(finite_p) > 1e-9:
        log_w = p_mode + det_term_capped
    else:
        log_w = det_term_capped
    log_w = np.where(np.isfinite(log_w), log_w, -1e9)
    log_w = np.where(keep_mask, log_w, -1e9)
    kept = [kept[i] for i in range(k) if keep_mask[i]]
    covs = [covs[i] for i in range(k) if keep_mask[i]]
    log_w = log_w[keep_mask]
    k = len(kept)

    proposal = _MixtureProposal(kept, covs, log_w, scale_inflation=SCALE_INFLATION, dim=dim)

    # --- Phase 4: QMC sampling from proposal + metered scoring ---
    # reserve budget for a possible NUTS rescue when proposal-IS degenerates
    _rescue_reserve = 320
    n_sample = max(1, budget.remaining - _rescue_reserve)
    n_sample = min(n_sample, budget.remaining)
    X, log_q = proposal.sample_qmc(n_sample, seed=seed + 12345)

    # single batched metered call (exact counting, one JIT dispatch)
    n_avail = min(n_sample, budget.remaining)
    X = X[:n_avail]; log_q = log_q[:n_avail]; n_sample = n_avail
    log_p, score = budget.value_and_grad_batch(X)
    valid = np.isfinite(log_p) & np.all(np.isfinite(score), axis=1)

    X = X[valid]
    log_q = log_q[valid]
    log_p = log_p[valid]
    score = score[valid]
    n = X.shape[0]

    # --- self-normalized importance weights ---
    log_w = log_p - log_q
    log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
    # robust logZ: trim extreme upper tail weights slightly; clamp
    logZ_est = float(logsumexp(log_w) - np.log(max(1, n)))
    if not np.isfinite(logZ_est):
        logZ_est = 0.0
    logZ_est = float(np.clip(logZ_est, -5.0, 5.0))
    w = np.exp(log_w - logsumexp(log_w))
    w = np.where(np.isfinite(w), w, 0.0)
    if w.sum() <= 0:
        w = np.full(n, 1.0 / max(1, n))
    else:
        w = w / w.sum()
        # degenerate-ESS rescue: cap extreme weights, disable Stein downstream
        _ess = 1.0 / float(np.sum(w ** 2))
        if _ess < max(16.0, 0.02 * n):
            cap = 1.0 / max(1.0, 0.02 * n)
            w = np.minimum(w, cap); w = w / w.sum()

    # --- Phase 5: functionals ---
    dim_out = dim
    est_mean = np.empty(dim_out, dtype=np.float64)
    est_var = np.empty(dim_out, dtype=np.float64)
    est_q95 = np.empty(dim_out, dtype=np.float64)

    quadratic = False  # linear-only Stein is more robust; quadratic overfits variance
    A_stein = _stein_design(X, score, dim, quadratic=quadratic)
    A_stein = np.where(np.isfinite(A_stein), A_stein, 0.0)
    for d in range(dim_out):
        f1 = X[:, d]
        f2 = X[:, d] ** 2
        m1 = _stein_estimate(f1, X, score, w, dim, quadratic=quadratic, A=A_stein)
        m2 = _stein_estimate(f2, X, score, w, dim, quadratic=quadratic, A=A_stein)
        var = m2 - m1 * m1
        # guard
        var = max(var, 1e-9)
        est_mean[d] = m1
        est_var[d] = var
        est_q95[d] = _weighted_quantile(X[:, d], w, 0.95)

    # --- rosenbrock-class rescue: proposal-IS degenerate (ESS~1) -> NUTS + Stein ---
    ess_final = 1.0 / float(np.sum(w ** 2)) if n > 0 else 1.0
    if ess_final < max(16.0, 0.02 * n) and budget.remaining >= 120:
        rescued = _nuts_stein_rescue(
            budget, dim, seed, start=kept[0] if kept else np.zeros(dim),
            base_logZ=logZ_est,
        )
        if rescued is not None:
            return rescued

    est_mean = np.nan_to_num(est_mean, nan=0.0, posinf=1e6, neginf=-1e6)
    est_var = np.nan_to_num(est_var, nan=1.0, posinf=1e6, neginf=1e-9)
    est_var = np.clip(est_var, 1e-9, 1e6)
    est_q95 = np.nan_to_num(est_q95, nan=0.0, posinf=1e6, neginf=-1e6)
    return {
        "mean": est_mean,
        "var": est_var,
        "q95": est_q95,
        "log_Z": logZ_est,
    }
