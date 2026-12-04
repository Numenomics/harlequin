"""Mutable solver for 04_beating_pathfinder: Fast Variational & Quasi-Newton Proposals.

Paradigm-true multi-path Pathfinder-style proposal:

1. **Multi-path quasi-Newton optimization trace**: L-BFGS-B from diverse starts
   (scipy L-BFGS-B builds inverse-Hessian quasi-Newton approximations along
   each trajectory); harvest converged endpoints as component centers, but
   filter out bound-trapped / non-finite endpoints and always retain an
   origin component for robustness on modeless targets (funnels, horseshoe).
2. **Curvature-aware scales**: full local Hessian of log-density at each
   center via central finite differences of the jax gradient; symmetrize;
   project to positive-definite precision by eigenvalue clipping; invert to
   local covariance; shrink + inflate.
3. **Expressive heavy-tailed mixture**: multivariate Student-t components
   (exact closed-form normalization) + broad defensive heavy-tailed tail
   component + a simple diagonal-Gaussian fallback candidate.
4. **Adaptive calibration (AIS-lite)**: pilot draws + Pareto-k-hat / IS-ESS
   self-scoring (PSIS diagnostic on pilot importance weights); scan tail
   index df and covariance inflation; **stage-2 pilot-adaptive spreading**:
   add curvature-aware components at high-log-w pilot points where the
   target density exceeds the proposal (funnel wings, tails, curvature).
5. **Exact normalized log_q**: mixture log-density with closed-form Student-t
   normalization; returned ``log_q`` == ``log_q_fn(samples)`` to <1e-6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from shared.gates import BudgetExceededError, CountedTarget
from shared.metrics import is_ess, pareto_khat

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

N_PATHS = 4                 # number of L-BFGS-B optimization paths
MAXITER_PER_PATH = 80       # iterations per path
BOUND = 8.0                 # L-BFGS-B box bound
CURV_EPS = 1e-4             # finite-difference step for Hessian probes
EIG_FLOOR = 1e-3            # precision eigenvalue floor (relative)
EIG_CAP = 1e8               # precision eigenvalue cap (relative)
COV_SHRINK = 0.05           # shrinkage of covariance toward diagonal
TAIL_SCALE = 3.0            # inflation of defensive component covariance
TAIL_WEIGHT = 0.08          # weight of defensive component
ORIGIN_WEIGHT = 0.05        # weight of robust origin component
PILOT_N = 384               # pilot draws per candidate for self-scoring
SPREAD_J = 4                # number of stage-2 spread components
SPREAD_WEIGHT = 0.20        # total weight moved to spread components
CANDIDATE_DFS = (3.0, 5.0, 10.0, 1.0e9)   # Student-t df candidates (1e9 ~ Gaussian)
CANDIDATE_SCALES = (1.0, 1.5)             # covariance inflation candidates
GAUSS_DF = 1.0e9

LOG_2PI = float(np.log(2.0 * np.pi))


# ---------------------------------------------------------------------------
# Mixture component
# ---------------------------------------------------------------------------


@dataclass
class TComp:
    """One multivariate Student-t (or Gaussian, df=1e9) mixture component."""

    loc: np.ndarray          # (d,)
    chol: np.ndarray         # (d, d) lower Cholesky of covariance
    log_det: float           # log |Sigma|
    log_norm: float          # log normalization constant
    df: float                # Student-t degrees of freedom
    weight: float            # mixture weight

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d = self.loc.shape[0]
        diff = arr - self.loc[None, :]
        sol = np.linalg.solve(self.chol, diff.T).T
        mahal = np.sum(sol**2, axis=-1)
        df = self.df
        if df >= GAUSS_DF:
            return -0.5 * mahal + self.log_norm
        return self.log_norm - 0.5 * (df + d) * np.log1p(mahal / df)


def _t_log_norm(d: int, df: float, log_det: float) -> float:
    if df >= GAUSS_DF:
        return -0.5 * d * LOG_2PI - 0.5 * log_det
    return float(
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * log_det
    )


def _regularize_cov(cov: np.ndarray, d: int) -> np.ndarray:
    cov = np.asarray(cov, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    diag = np.clip(np.diag(cov), EIG_FLOOR, None)
    cov = (1.0 - COV_SHRINK) * cov + COV_SHRINK * np.diag(diag)
    if not np.all(np.isfinite(cov)):
        cov = np.diag(diag)
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return np.eye(d)
    max_eig = float(np.max(eigvals)) if eigvals.size else 1.0
    if not np.isfinite(max_eig) or max_eig <= 0.0:
        max_eig = 1.0
    floor = max(EIG_FLOOR * max_eig, 1e-9)
    cap = max(EIG_CAP * max_eig, floor * 10.0)
    eigvals_clipped = np.clip(eigvals, floor, cap)
    cov_reg = (eigvecs * eigvals_clipped[None, :]) @ eigvecs.T
    cov_reg = 0.5 * (cov_reg + cov_reg.T)
    if not np.all(np.isfinite(cov_reg)):
        return np.diag(diag)
    return cov_reg


def _make_component(loc: np.ndarray, cov: np.ndarray, df: float, weight: float) -> TComp | None:
    d = loc.shape[0]
    cov_reg = _regularize_cov(cov, d)
    chol = None
    for jitter in (0.0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1):
        try:
            chol = np.linalg.cholesky(cov_reg + jitter * np.eye(d))
            break
        except np.linalg.LinAlgError:
            continue
    if chol is None:
        chol = np.diag(np.sqrt(np.clip(np.diag(cov_reg), 1e-9, None)))
    log_det = float(2.0 * np.sum(np.log(np.diag(chol))))
    if not np.isfinite(log_det):
        return None
    log_norm = _t_log_norm(d, df, log_det)
    return TComp(loc=loc.astype(np.float64), chol=chol, log_det=log_det, log_norm=log_norm, df=df, weight=weight)


def _gauss_component(loc: np.ndarray, scales: np.ndarray, weight: float) -> TComp | None:
    scales = np.clip(np.asarray(scales, dtype=np.float64), 1e-3, 1e3)
    cov = np.diag(scales**2)
    return _make_component(loc, cov, GAUSS_DF, weight)


# ---------------------------------------------------------------------------
# Mixture log-density + sampling
# ---------------------------------------------------------------------------


def _mixture_logpdf(comps: list[TComp], x: np.ndarray) -> np.ndarray:
    arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
    logs = np.stack([np.log(max(c.weight, 1e-12)) + c.logpdf(arr) for c in comps], axis=0)
    return logsumexp(logs, axis=0)


def _sample_mixture(comps: list[TComp], n: int, rng: np.random.Generator) -> np.ndarray:
    k = len(comps)
    d = comps[0].loc.shape[0]
    weights = np.array([max(c.weight, 0.0) for c in comps], dtype=np.float64)
    if not np.all(np.isfinite(weights)) or weights.sum() <= 0.0:
        weights = np.ones(k)
    weights /= weights.sum()
    idx = rng.choice(k, size=n, p=weights)
    out = np.empty((n, d), dtype=np.float64)
    for j, c in enumerate(comps):
        m = int(np.sum(idx == j))
        if m == 0:
            continue
        z = rng.standard_normal((m, d))
        pts = z @ c.chol.T
        if c.df < GAUSS_DF:
            u = rng.chisquare(c.df, size=m)
            pts = pts / np.sqrt(np.clip(u / c.df, 1e-12, None))[:, None]
        out[idx == j] = c.loc[None, :] + pts
    return out


def _renormalize(comps: list[TComp]) -> list[TComp]:
    total = sum(max(c.weight, 0.0) for c in comps)
    if total <= 0.0 or not np.isfinite(total):
        for c in comps:
            c.weight = 1.0 / len(comps)
    else:
        for c in comps:
            c.weight = max(c.weight, 0.0) / total
    return comps


# ---------------------------------------------------------------------------
# Curvature estimation
# ---------------------------------------------------------------------------


def _value_grad(ct: CountedTarget, x: np.ndarray) -> tuple[float, np.ndarray]:
    try:
        val, grad = ct.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        v = float(val)
        g = np.asarray(grad, dtype=np.float64)
    except BudgetExceededError:
        raise
    except Exception:
        return -np.inf, np.zeros_like(x)
    if not np.isfinite(v) or not np.all(np.isfinite(g)):
        return -np.inf, np.zeros_like(x)
    return v, g


def _log_prob(ct: CountedTarget, x: np.ndarray) -> float:
    try:
        v = float(ct.log_prob(jnp.asarray(x, dtype=jnp.float64)))
    except BudgetExceededError:
        raise
    except Exception:
        return -np.inf
    return v if np.isfinite(v) else -np.inf


def _hessian_logp(ct: CountedTarget, x: np.ndarray, eps: float) -> np.ndarray:
    d = x.shape[0]
    H = np.zeros((d, d), dtype=np.float64)
    scale = np.maximum(np.abs(x), 1.0)
    for k in range(d):
        h = eps * scale[k]
        e = np.zeros(d, dtype=np.float64)
        e[k] = h
        _, gp = _value_grad(ct, x + e)
        _, gm = _value_grad(ct, x - e)
        H[:, k] = (gp - gm) / (2.0 * h)
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        H = np.zeros((d, d), dtype=np.float64)
    return H


def _cov_from_hessian(H_lp: np.ndarray, d: int, fallback_scale: float = 1.0) -> np.ndarray:
    precision = -0.5 * (H_lp + H_lp.T)
    try:
        eigvals, eigvecs = np.linalg.eigh(precision)
    except np.linalg.LinAlgError:
        return fallback_scale * np.eye(d)
    max_eig = float(np.max(np.abs(eigvals))) if eigvals.size else 1.0
    if not np.isfinite(max_eig) or max_eig <= 0.0:
        max_eig = 1.0
    floor = max(EIG_FLOOR * max_eig, 1e-6)
    cap = max(EIG_CAP * max_eig, floor * 10.0)
    eigvals_clipped = np.clip(eigvals, floor, cap)
    cov = (eigvecs * (1.0 / eigvals_clipped)[None, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    if not np.all(np.isfinite(cov)):
        return fallback_scale * np.eye(d)
    return cov


# ---------------------------------------------------------------------------
# Multi-path quasi-Newton optimization trace
# ---------------------------------------------------------------------------


def _multipath_trace(
    ct: CountedTarget, dim: int, rng: np.random.Generator, n_paths: int
) -> tuple[list[np.ndarray], np.ndarray, list[float]]:
    def neg_val_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = _value_grad(ct, np.asarray(x_np, dtype=np.float64))
        if not np.isfinite(v):
            return 1e12, np.zeros(dim, dtype=np.float64)
        return -v, -g

    bounds = [(-BOUND, BOUND)] * dim
    starts = [np.zeros(dim, dtype=np.float64)]
    for _ in range(max(n_paths - 1, 0)):
        starts.append(rng.normal(0.0, 1.5, size=dim))
    starts = starts[:n_paths]

    raw_endpoints: list[tuple[np.ndarray, float]] = []
    best_x = np.zeros(dim, dtype=np.float64)
    best_val = -np.inf

    for x0 in starts:
        try:
            res = minimize(
                neg_val_and_grad,
                np.clip(x0, -BOUND, BOUND),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": MAXITER_PER_PATH, "ftol": 1e-6, "gtol": 1e-5},
            )
            end = np.asarray(res.x, dtype=np.float64)
            end_lp = -float(res.fun)
        except BudgetExceededError:
            raise
        except Exception:
            end = np.asarray(x0, dtype=np.float64)
            end_lp = _log_prob(ct, end)
        if not np.all(np.isfinite(end)):
            continue
        raw_endpoints.append((end, end_lp if np.isfinite(end_lp) else -np.inf))
        if np.isfinite(end_lp) and end_lp > best_val:
            best_val = end_lp
            best_x = end.copy()

    # filter: drop bound-trapped endpoints (on box boundary) unless nothing left
    eps_bound = 1e-3

    def at_bound(p: np.ndarray) -> bool:
        return bool(np.any(np.abs(p) >= BOUND - eps_bound))

    filtered = [(p, v) for (p, v) in raw_endpoints if not at_bound(p)]
    pool = filtered if filtered else raw_endpoints

    # recompute global best among kept pool
    if pool:
        pool_best = max(pool, key=lambda t: t[1])
        if np.isfinite(pool_best[1]):
            best_x = pool_best[0].copy()

    points: list[np.ndarray] = []
    for p, _ in pool:
        if not any(np.linalg.norm(p - q) < 1e-3 for q in points):
            points.append(p)
    # always retain origin robustness component
    origin = np.zeros(dim, dtype=np.float64)
    if not any(np.linalg.norm(origin - q) < 1e-3 for q in points):
        points.append(origin)
    if not points:
        points = [origin]
    lps = [_log_prob(ct, p) for p in points]
    return points, best_x, lps


# ---------------------------------------------------------------------------
# Build mixture
# ---------------------------------------------------------------------------


def _curvature_cov(ct: CountedTarget, p: np.ndarray, dim: int, cov_scale: float) -> np.ndarray:
    H = _hessian_logp(ct, p, CURV_EPS)
    cov = _cov_from_hessian(H, dim, fallback_scale=1.0)
    return cov * cov_scale


def _build_components(
    ct: CountedTarget,
    points: list[np.ndarray],
    best_x: np.ndarray,
    dim: int,
    df: float,
    cov_scale: float,
) -> list[TComp]:
    k = len(points)
    comps: list[TComp] = []
    covs: list[np.ndarray] = []

    for p in points:
        try:
            cov = _curvature_cov(ct, p, dim, cov_scale)
        except Exception:
            cov = cov_scale * np.eye(dim)
        covs.append(cov)
        comp = _make_component(p, cov, df, 1.0)
        if comp is not None:
            comps.append(comp)

    if not comps:
        comps = [_make_component(np.zeros(dim), np.eye(dim), df, 1.0)]  # type: ignore[list-item]
        comps = [c for c in comps if c is not None]

    # renormalize main comps leaving room for tail + origin
    n_main = len(comps)
    main_total = max(1.0 - TAIL_WEIGHT - ORIGIN_WEIGHT, 0.1)
    for c in comps:
        c.weight = main_total / n_main

    # broad defensive heavy-tailed component at global best
    if covs:
        broad_cov = np.mean(np.stack(covs, axis=0), axis=0) * (TAIL_SCALE**2)
    else:
        broad_cov = (TAIL_SCALE**2) * np.eye(dim)
    if len(points) > 1:
        spread = np.var(np.stack(points, axis=0), axis=0)
        broad_cov = broad_cov + np.diag(np.clip(spread, 0.0, None))
    if not np.all(np.isfinite(broad_cov)):
        broad_cov = (TAIL_SCALE**2) * np.eye(dim)
    loc = best_x if np.all(np.isfinite(best_x)) else np.zeros(dim)
    tail = _make_component(loc, broad_cov, min(df, 4.0), TAIL_WEIGHT)
    if tail is not None:
        comps.append(tail)

    # robust origin component
    origin_cov = np.eye(dim) * (TAIL_SCALE * cov_scale)
    origin_comp = _make_component(np.zeros(dim), origin_cov, min(df, 4.0), ORIGIN_WEIGHT)
    if origin_comp is not None:
        comps.append(origin_comp)

    return _renormalize(comps)


def _simple_diag_candidate(
    ct: CountedTarget, best_x: np.ndarray, dim: int
) -> TComp | None:
    """Baseline-style single diagonal Gaussian at global best (robust fallback)."""
    H = _hessian_logp(ct, best_x, CURV_EPS)
    precision = -0.5 * (H + H.T)
    diag_prec = np.clip(np.diag(precision), EIG_FLOOR, 1e4)
    scales = 1.0 / np.sqrt(diag_prec)
    scales = np.clip(scales, 0.3, 5.0)
    loc = best_x if np.all(np.isfinite(best_x)) else np.zeros(dim)
    return _gauss_component(loc, scales, 1.0)


# ---------------------------------------------------------------------------
# Pilot self-scoring (AIS-lite + PSIS diagnostic)
# ---------------------------------------------------------------------------


def _pilot_logw(
    ct: CountedTarget, comps: list[TComp], n_pilot: int, rng: np.random.Generator
) -> np.ndarray | None:
    pts = _sample_mixture(comps, n_pilot, rng)
    log_q = _mixture_logpdf(comps, pts)
    log_p = np.array([_log_prob(ct, x) for x in pts], dtype=np.float64)
    log_w = log_p - log_q
    good = np.isfinite(log_w)
    if good.sum() < 32:
        return None
    return log_w[good]


def _score_logw(log_w: np.ndarray | None) -> float:
    if log_w is None or log_w.size < 32:
        return -1e9
    try:
        khat = pareto_khat(log_w)
    except Exception:
        khat = np.inf
    if not np.isfinite(khat):
        khat = 10.0
    ess_ratio = is_ess(log_w) / max(log_w.size, 1)
    frac_good = 1.0 if khat < 0.7 else 0.0
    return float(frac_good + 0.3 * ess_ratio - 0.05 * max(khat, 0.0))


def _pilot_points_and_logw(
    ct: CountedTarget, comps: list[TComp], n_pilot: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray] | None:
    pts = _sample_mixture(comps, n_pilot, rng)
    log_q = _mixture_logpdf(comps, pts)
    log_p = np.array([_log_prob(ct, x) for x in pts], dtype=np.float64)
    log_w = log_p - log_q
    good = np.isfinite(log_w)
    if good.sum() < 32:
        return None
    return pts[good], log_w[good]


def _spread_components(
    ct: CountedTarget,
    base_comps: list[TComp],
    pilot: tuple[np.ndarray, np.ndarray],
    dim: int,
    df: float,
    cov_scale: float,
    n_spread: int,
) -> list[TComp] | None:
    """Add curvature-aware components at high-log-w pilot points (stage-2 AIS)."""
    pts, log_w = pilot
    if pts.shape[0] < n_spread + 8:
        return None
    order = np.argsort(log_w)[::-1]
    chosen: list[np.ndarray] = []
    # greedy diverse selection among top region
    for idx in order[: max(4 * n_spread, n_spread)]:
        cand = pts[idx]
        if all(np.linalg.norm(cand - c) > 1e-2 for c in chosen):
            chosen.append(cand)
        if len(chosen) >= n_spread:
            break
    if not chosen:
        return None

    new_comps = [c for c in base_comps]
    # base broad scale reference
    try:
        ref_cov = np.mean([c.chol @ c.chol.T for c in base_comps], axis=0)
    except Exception:
        ref_cov = np.eye(dim)
    for cand in chosen:
        try:
            cov = _curvature_cov(ct, cand, dim, cov_scale)
        except Exception:
            cov = cov_scale * ref_cov
        # ensure not degenerate relative to base
        cov = 0.5 * cov + 0.5 * ref_cov * 0.25
        comp = _make_component(cand, cov, df, 1.0)
        if comp is not None:
            new_comps.append(comp)

    n = len(new_comps)
    # reduce main weights to make room for spread share
    for c in new_comps:
        c.weight *= (1.0 - SPREAD_WEIGHT)
    added = new_comps[len(base_comps):]
    for c in added:
        c.weight = SPREAD_WEIGHT / max(len(added), 1)
    return _renormalize(new_comps)


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


def fit_and_sample(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Multi-path + curvature-aware heavy-tailed mixture proposal + exact log_q."""
    rng = np.random.default_rng(seed)

    try:
        points, best_x, _lps = _multipath_trace(counted_target, dim, rng, N_PATHS)
    except Exception:
        points, best_x = [np.zeros(dim, dtype=np.float64)], np.zeros(dim, dtype=np.float64)

    pilot_rng = np.random.default_rng(seed + 12345)

    # candidate: robust simple diagonal Gaussian at global best
    candidates: list[list[TComp]] = []
    try:
        simple = _simple_diag_candidate(counted_target, best_x, dim)
        if simple is not None:
            candidates.append([simple])
    except Exception:
        pass

    # scan rich mixture (df, cov_scale)
    rich_cache: list[tuple[list[TComp], float, float]] = []
    for cov_scale in CANDIDATE_SCALES:
        for df in CANDIDATE_DFS:
            try:
                comps = _build_components(counted_target, points, best_x, dim, df, cov_scale)
            except Exception:
                continue
            if not comps:
                continue
            candidates.append(comps)
            rich_cache.append((comps, df, cov_scale))

    # ---- stage-1 selection ----
    best_comps: list[TComp] | None = None
    best_score = -1e18
    best_pilot: tuple[np.ndarray, np.ndarray] | None = None
    best_df = CANDIDATE_DFS[0]
    best_scale = CANDIDATE_SCALES[0]

    for comps in candidates:
        pilot = _pilot_points_and_logw(counted_target, comps, PILOT_N, pilot_rng)
        log_w = None if pilot is None else pilot[1]
        score = _score_logw(log_w)
        if score > best_score:
            best_score = score
            best_comps = comps
            best_pilot = pilot
            # recover df/scale if this is a rich comp
            for (rc, d_, s_) in rich_cache:
                if rc is comps:
                    best_df, best_scale = d_, s_
                    break

    # ---- stage-2 pilot-adaptive spreading ----
    if best_comps is not None and best_pilot is not None and len(best_comps) >= 1:
        try:
            spread = _spread_components(
                counted_target, best_comps, best_pilot, dim, best_df, best_scale, SPREAD_J
            )
        except Exception:
            spread = None
        if spread is not None:
            pilot2 = _pilot_points_and_logw(counted_target, spread, PILOT_N, pilot_rng)
            log_w2 = None if pilot2 is None else pilot2[1]
            if _score_logw(log_w2) >= _score_logw(best_pilot[1] if best_pilot else None):
                best_comps = spread

    if best_comps is None:
        loc = best_x if np.all(np.isfinite(best_x)) else np.zeros(dim)
        best_comps = [
            TComp(
                loc=np.asarray(loc, dtype=np.float64),
                chol=np.eye(dim),
                log_det=0.0,
                log_norm=-0.5 * dim * LOG_2PI,
                df=GAUSS_DF,
                weight=1.0,
            )
        ]

    comps = _renormalize(best_comps)

    def log_q_fn(thetas: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
        out = _mixture_logpdf(comps, arr)
        return np.where(np.isfinite(out), out, -1e12)

    samples = _sample_mixture(comps, n_samples, rng)
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    log_q = np.asarray(log_q_fn(samples), dtype=np.float64).ravel()
    log_q = np.nan_to_num(log_q, nan=-1e12, posinf=-1e12, neginf=-1e12)

    return samples, log_q, log_q_fn
