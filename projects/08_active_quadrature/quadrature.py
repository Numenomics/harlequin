"""Mutable solver for 08_active_quadrature: Active Posterior Quadrature + Control Variates.

Two-stage Active Adaptive Importance Quadrature (AMIS-QMC) under a strict
<= 1,000 target evaluation budget (public MeteredTarget API only):

  1. **Discovery + Mode Finding**: scrambled Sobol probes followed by
     multi-start L-BFGS-B and central-difference Laplace Hessians.
  2. **Stage-1 Defensive Student-t Warped QMC**: builds a heavy-tailed
     multivariate Student-t (df=5) Laplace mixture q_1 and evaluates n_1
     warped scrambled Sobol points in one batched metered value_and_grad call.
  3. **Active Acquisition & Stage-2 Refinement**: scores Stage-1 nodes by
     log-weight discrepancy log p(x) - log q_1(x) (where target mass is
     under-covered), fits a moment-matched component plus active local
     Student-t components around the highest-discrepancy distinct nodes,
     forms q_2, and evaluates n_2 warped Sobol points from q_2.
  4. **Balance-Heuristic MIS + Stein Zero-Variance Control Variates**:
     combines all Stage-1 and Stage-2 nodes under the exact mixture density
     q_mix = (n_1/n) q_1 + (n_2/n) q_2 (no raw weight capping, no log_Z
     clipping), and applies exact zero-mean Stein control variates
     (score_i, 1 + x_i * score_i) to mean and second-moment functionals.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2, norm, qmc

from shared.gates import MeteredTarget

_STUDENT_DF = 5.0
_SCALE_INFLATION = 1.25


class _Budget:
    """Track and enforce the metered evaluation budget via public MeteredTarget API."""

    def __init__(self, target: MeteredTarget, max_evals: int) -> None:
        self.target = target
        self.max_evals = max_evals
        self._vag_batch = None
        self._vag_dim = None

    @property
    def used(self) -> int:
        return int(self.target.total_calls)

    @property
    def remaining(self) -> int:
        return max(0, self.max_evals - self.used)

    def log_prob(self, x: np.ndarray) -> float:
        if self.remaining < 1:
            raise RuntimeError("budget exhausted")
        return float(self.target.log_prob(jnp.asarray(x, dtype=jnp.float64)))

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self.remaining < 1:
            raise RuntimeError("budget exhausted")
        v, g = self.target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    def value_and_grad_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Batched metered value_and_grad via public target.value_and_grad."""
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if self.remaining < n:
            raise RuntimeError("budget exhausted")
        if self._vag_batch is None or self._vag_dim != X.shape[1]:
            self._vag_batch = jax.jit(jax.vmap(self.target.value_and_grad))
            self._vag_dim = X.shape[1]
        v, g = self._vag_batch(jnp.asarray(X, dtype=jnp.float64))
        return np.asarray(v, dtype=np.float64), np.asarray(g, dtype=np.float64)


# ---------------------------------------------------------------------------
# Phase 1: Discovery, Multi-Start L-BFGS, and Laplace Hessians
# ---------------------------------------------------------------------------


def _discovery(budget: _Budget, dim: int, seed: int, k0: int, box: float) -> tuple[np.ndarray, np.ndarray]:
    k0 = max(1, min(k0, budget.remaining))
    sob = qmc.Sobol(d=dim, scramble=True, seed=seed)
    u = sob.random(n=k0)
    xs = box * (2.0 * u - 1.0)
    vals = np.empty(k0, dtype=np.float64)
    for i in range(k0):
        if budget.remaining < 1:
            xs = xs[:i]
            vals = vals[:i]
            break
        vals[i] = budget.log_prob(xs[i])
    order = np.argsort(vals)[::-1]
    return xs[order], vals[order]


def _lbfgs_from(budget: _Budget, x0: np.ndarray, maxiter: int, min_remaining: int) -> tuple[np.ndarray, float] | None:
    if budget.remaining <= min_remaining:
        return None
    x0 = np.asarray(x0, dtype=np.float64)
    best_x = x0.copy()
    best_v = -np.inf

    def objective(x: np.ndarray):
        nonlocal best_x, best_v
        v, g = budget.value_and_grad(x)
        if np.isfinite(v) and v > best_v:
            best_v = v
            best_x = np.asarray(x, dtype=np.float64).copy()
        if not (np.isfinite(v) and np.all(np.isfinite(g))):
            return 1e12, np.zeros_like(x)
        return -v, -g

    try:
        minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "maxls": 25, "ftol": 1e-14, "gtol": 1e-7},
        )
    except Exception:
        pass
    if not (np.isfinite(best_v) and np.all(np.isfinite(best_x))):
        return None
    return best_x, best_v


def _cluster_modes(modes: list[np.ndarray], tol: float = 0.5) -> list[np.ndarray]:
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
    seeds: list[np.ndarray],
    dim: int,
    max_modes: int,
    maxiter: int,
    min_remaining: int,
) -> list[tuple[np.ndarray, float]]:
    found: list[tuple[np.ndarray, float]] = []
    for s in seeds:
        if budget.remaining <= min_remaining:
            break
        res = _lbfgs_from(budget, s, maxiter=maxiter, min_remaining=min_remaining)
        if res is not None:
            found.append(res)
            if len(_cluster_modes([m for m, _ in found])) >= max_modes:
                break
    if not found:
        return [(np.zeros(dim, dtype=np.float64), 0.0)]
    # Sort by highest log-density first so cluster representatives keep the peak
    found.sort(key=lambda pair: pair[1], reverse=True)
    clusters: list[tuple[np.ndarray, float]] = []
    for m, v in found:
        placed = False
        for i, (c, cv) in enumerate(clusters):
            if np.linalg.norm(m - c) <= 0.5 * (1.0 + np.linalg.norm(c)):
                if v > cv:
                    clusters[i] = (m.copy(), v)
                placed = True
                break
        if not placed:
            clusters.append((m.copy(), v))
    return clusters


def _numerical_hessian(budget: _Budget, x: np.ndarray, min_remaining: int) -> np.ndarray:
    """Central-difference Hessian of log p at x using 2*dim metered score calls."""
    dim = x.shape[0]
    hs = np.maximum(1e-3, 1e-3 * (1.0 + np.abs(x)))
    available = budget.remaining - min_remaining
    if available < 2 * dim:
        Hdiag = np.full(dim, -1.0, dtype=np.float64)
        for j in range(dim):
            if budget.remaining <= min_remaining + 1:
                break
            e = np.zeros(dim, dtype=np.float64)
            e[j] = hs[j]
            _, gp = budget.value_and_grad(x + e)
            _, gm = budget.value_and_grad(x - e)
            val = (gp[j] - gm[j]) / (2.0 * hs[j])
            if np.isfinite(val):
                Hdiag[j] = val
        return np.diag(Hdiag)

    H = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[j] = hs[j]
        _, gp = budget.value_and_grad(x + e)
        _, gm = budget.value_and_grad(x - e)
        H[:, j] = (gp - gm) / (2.0 * hs[j])
    return 0.5 * (H + H.T)


def _pd(cov: np.ndarray, floor: float = 1e-6, cap: float = 1e6) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    try:
        ev, V = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return np.eye(cov.shape[0], dtype=np.float64)
    ev = np.clip(ev, floor, cap)
    out = (V * ev) @ V.T
    return 0.5 * (out + out.T)


def _covariance_from_hessian(H: np.ndarray, dim: int) -> np.ndarray:
    prec = -0.5 * (H + H.T)
    try:
        evals, evecs = np.linalg.eigh(prec)
    except np.linalg.LinAlgError:
        return np.eye(dim, dtype=np.float64)
    max_ev = float(np.max(np.abs(evals))) if evals.size else 1.0
    # Floor precision at 0.05 so non-concave saddle/ridge points never blow up cov or logdet
    floor = max(0.05, 1e-4 * max_ev)
    evals_c = np.clip(evals, floor, max(floor * 1e6, 1e6))
    cov = (evecs * (1.0 / evals_c)) @ evecs.T
    cov = 0.5 * (cov + cov.T)
    cov = 0.9 * cov + 0.1 * np.diag(np.diag(cov))
    return _pd(cov, floor=1e-6, cap=25.0)


# ---------------------------------------------------------------------------
# Phase 2 & 3: Defensive Multivariate Student-t Mixture Proposal & Warped QMC
# ---------------------------------------------------------------------------


class _DefensiveTMixture:
    """Defensive multivariate Student-t mixture (per-component df) with warped Sobol QMC."""

    def __init__(
        self,
        means: list[np.ndarray],
        covs: list[np.ndarray],
        log_weights: np.ndarray,
        dfs: list[float] | np.ndarray,
    ) -> None:
        self.dim = int(means[0].shape[0])
        self.k = len(means)
        self.dfs = np.asarray(dfs, dtype=np.float64)
        self.means = np.stack(means, axis=0).astype(np.float64)
        self.covs = np.stack([_pd(c) for c in covs], axis=0).astype(np.float64)
        self.chols = np.stack([np.linalg.cholesky(c) for c in self.covs], axis=0)
        self.logdets = np.array(
            [2.0 * float(np.sum(np.log(np.diag(L)))) for L in self.chols],
            dtype=np.float64,
        )
        lw = np.asarray(log_weights, dtype=np.float64)
        lw = lw - logsumexp(lw)
        self.log_weights = lw
        self.weights = np.exp(lw)
        self._log_norms = np.array(
            [
                float(
                    gammaln(0.5 * (df + self.dim))
                    - gammaln(0.5 * df)
                    - 0.5 * self.dim * np.log(df * np.pi)
                )
                for df in self.dfs
            ],
            dtype=np.float64,
        )

    def sample_qmc(self, n: int, seed: int) -> np.ndarray:
        """Draw n warped scrambled Sobol QMC points from the defensive mixture."""
        d = self.dim
        sob = qmc.Sobol(d=d + 2, scramble=True, seed=seed)
        # Draw next power of 2 and slice to preserve Sobol balance properties cleanly
        m = int(np.ceil(np.log2(max(n, 2))))
        u = np.clip(sob.random_base2(m=m)[:n], 1e-9, 1.0 - 1e-9)

        u_comp = (u[:, 0] + np.arange(n) / max(n, 1)) % 1.0
        comps = np.clip(np.searchsorted(np.cumsum(self.weights), u_comp), 0, self.k - 1)

        z_norm = norm.ppf(u[:, 2:])  # (n, d)
        X = np.empty((n, d), dtype=np.float64)
        for k in range(self.k):
            mask = comps == k
            if np.any(mask):
                df_k = self.dfs[k]
                rad = np.sqrt(chi2.ppf(u[mask, 1], df=df_k) / df_k)
                X[mask] = self.means[k] + (z_norm[mask] / rad[:, None]) @ self.chols[k].T
        return X

    def log_density(self, X: np.ndarray) -> np.ndarray:
        """Exact log-density of the defensive Student-t mixture."""
        n = X.shape[0]
        comp_lp = np.empty((n, self.k), dtype=np.float64)
        for k in range(self.k):
            df_k = self.dfs[k]
            diff = X - self.means[k]
            sol = np.linalg.solve(self.chols[k], diff.T).T
            quad = np.sum(sol**2, axis=1)
            comp_lp[:, k] = (
                self.log_weights[k]
                + self._log_norms[k]
                - 0.5 * self.logdets[k]
                - 0.5 * (df_k + self.dim) * np.log1p(quad / df_k)
            )
        return logsumexp(comp_lp, axis=1)


# ---------------------------------------------------------------------------
# Phase 4: Stein Zero-Variance Control Variates & Weighted Quantiles
# ---------------------------------------------------------------------------


def _stein_design(X: np.ndarray, score: np.ndarray, dim: int) -> np.ndarray:
    """Exact zero-mean Stein control-variate basis: [score_i, 1 + x_i * score_i]."""
    n = X.shape[0]
    A = np.empty((n, 2 * dim), dtype=np.float64)
    A[:, 0:dim] = score
    A[:, dim : 2 * dim] = 1.0 + X * score
    return A


def _stein_estimate(f: np.ndarray, A: np.ndarray, w: np.ndarray, dim: int) -> float:
    """Self-normalized IS + weighted ridge Stein control variate."""
    n = len(f)
    sw = np.clip(w, 0.0, None)
    sumw = float(sw.sum())
    if sumw <= 0.0 or n < 4:
        return float(np.mean(f))
    wn = sw / sumw
    plain = float(np.dot(wn, f))
    if not np.isfinite(plain):
        return float(np.mean(f))

    ess = 1.0 / float(np.sum(wn**2))
    if ess < max(24.0, 1.5 * (2 * dim + 1)):
        return plain

    good = np.all(np.isfinite(A), axis=1) & np.isfinite(f)
    if good.sum() < 4:
        return plain
    Ag = A[good]
    fg = f[good]
    wg = wn[good]
    wg = wg / wg.sum()

    col_scale = np.sqrt(wg @ (Ag**2)) + 1e-9
    A_aug = np.concatenate([np.ones((good.sum(), 1)), Ag / col_scale], axis=1)
    sw_sqrt = np.sqrt(wg)
    Aw = A_aug * sw_sqrt[:, None]
    yw = fg * sw_sqrt
    G = Aw.T @ Aw
    b = Aw.T @ yw
    nparam = A_aug.shape[1]
    ridge = 1e-6 * (np.trace(G) / max(1, nparam) + 1e-12)
    pen = ridge * np.eye(nparam)
    pen[0, 0] = 0.0
    try:
        theta = np.linalg.solve(G + pen, b)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(G + pen, b, rcond=None)[0]
    if not np.all(np.isfinite(theta)):
        return plain

    theta_stein = theta[1:] / col_scale
    resid = fg - Ag @ theta_stein
    cv_est = float(theta[0])
    var_plain = float(np.dot(wg, (fg - plain) ** 2))
    var_cv = float(np.dot(wg, (resid - np.dot(wg, resid)) ** 2))
    if np.isfinite(cv_est) and var_cv < var_plain * 0.98:
        return cv_est
    return float(np.dot(wg, fg))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0.0:
        return float(np.quantile(values, q))
    cw = cw / cw[-1]
    if q <= cw[0]:
        return float(v[0])
    if q >= cw[-1]:
        return float(v[-1])
    idx = np.searchsorted(cw, q)
    x0, x1 = v[idx - 1], v[idx]
    y0, y1 = cw[idx - 1], cw[idx]
    if y1 == y0:
        return float(x1)
    return float(x0 + ((q - y0) / (y1 - y0)) * (x1 - x0))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def estimate_functionals(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    n_points: int = 512,
    proposal_scale: float = 2.5,
) -> dict[str, np.ndarray | float]:
    """Two-stage Active Adaptive Student-t Warped QMC + Balance-Heuristic MIS + Stein CV."""
    del n_points, proposal_scale
    max_evals = int(metered_target.max_evals) if metered_target.max_evals else 1000
    budget = _Budget(metered_target, max_evals)

    # Reserve at least 480 evals for the two active QMC stages
    n_qmc_min = 480
    disc_k0 = 64 if dim <= 12 else 128
    mode_min_remaining = n_qmc_min + 2 * dim + 8
    mode_maxiter = 45

    # --- Phase 1: Sobol discovery + multi-start L-BFGS + Laplace Hessians ---
    disc_pts, _ = _discovery(budget, dim, seed, k0=disc_k0, box=8.0)

    n_starts = 5 if dim <= 12 else 6
    top = disc_pts[: max(1, min(len(disc_pts), n_starts))]
    mid_pt = disc_pts[len(disc_pts) // 2 : len(disc_pts) // 2 + 1]
    seeds = [np.zeros(dim, dtype=np.float64)] + list(top) + list(mid_pt)
    seeds = seeds[: max(1, budget.remaining - mode_min_remaining)]

    modes = _find_modes(
        budget,
        seeds,
        dim,
        max_modes=8 if dim <= 12 else 10,
        maxiter=mode_maxiter,
        min_remaining=mode_min_remaining,
    )

    kept: list[np.ndarray] = []
    covs: list[np.ndarray] = []
    p_mode_list: list[float] = []
    for m, vm in modes:
        need = 2 * dim + 2
        if budget.remaining - need < n_qmc_min:
            break
        H = _numerical_hessian(budget, m, min_remaining=n_qmc_min)
        kept.append(m)
        covs.append(_covariance_from_hessian(H, dim))
        p_mode_list.append(vm)
    if not kept:
        kept = [np.zeros(dim, dtype=np.float64)]
        covs = [np.eye(dim, dtype=np.float64)]
        p_mode_list = [0.0]

    k = len(kept)
    det_term = np.array([0.5 * np.linalg.slogdet(c)[1] for c in covs], dtype=np.float64)
    p_mode = np.array(p_mode_list, dtype=np.float64)

    finite_p = p_mode[np.isfinite(p_mode)]
    best_p = float(finite_p.max()) if finite_p.size else 0.0
    keep_mask = np.array(
        [(np.isfinite(p_mode[i]) and (p_mode[i] >= best_p - 12.0 or k == 1)) for i in range(k)]
    )
    if not np.any(keep_mask):
        keep_mask[:] = True
    best_idx = int(np.argmax(np.where(np.isfinite(p_mode), p_mode, -np.inf)))
    det_ref = float(det_term[best_idx]) if np.isfinite(det_term[best_idx]) else 0.0
    det_term_capped = np.clip(det_term, det_ref - 10.0, det_ref + 4.0)
    log_w_modes = (p_mode + det_term_capped) if (finite_p.size and np.ptp(finite_p) > 1e-9) else det_term_capped
    log_w_modes = np.where(np.isfinite(log_w_modes) & keep_mask, log_w_modes, -1e9)
    kept = [kept[i] for i in range(k) if keep_mask[i]]
    covs = [covs[i] for i in range(k) if keep_mask[i]]
    log_w_modes = log_w_modes[keep_mask]

    # Build Stage-1 defensive mixture: per mode, 70% tight (df=30, 1.05x) + 30% heavy-tailed (df=4, 1.4x)
    mode_w = np.exp(log_w_modes - logsumexp(log_w_modes))
    q1_means = list(kept) + list(kept)
    q1_covs = [(1.05**2) * c for c in covs] + [(1.40**2) * c for c in covs]
    q1_dfs = [30.0] * len(kept) + [4.0] * len(kept)
    q1_w = np.concatenate([0.70 * mode_w, 0.30 * mode_w])
    q1 = _DefensiveTMixture(q1_means, q1_covs, np.log(np.clip(q1_w, 1e-12, None)), dfs=q1_dfs)

    # --- Phase 2: Stage-1 Warped Sobol QMC ---
    rem = budget.remaining
    n1 = 256 if rem >= 384 else (128 if rem >= 192 else max(32, rem // 2))
    n1 = min(n1, rem)
    X1 = q1.sample_qmc(n1, seed=seed + 1001)
    lp1, sc1 = budget.value_and_grad_batch(X1)
    lq1_1 = q1.log_density(X1)

    valid1 = np.isfinite(lp1) & np.isfinite(lq1_1) & np.all(np.isfinite(sc1), axis=1)
    X1_v, lp1_v, sc1_v, lq1_1v = X1[valid1], lp1[valid1], sc1[valid1], lq1_1[valid1]

    # --- Phase 3: Active Acquisition & Stage-2 Adaptive Refinement ---
    n2 = budget.remaining
    if n2 >= 32 and len(X1_v) >= 16:
        # Active acquisition score: log-weight discrepancy log p(x) - log q_1(x)
        lw1 = lp1_v - lq1_1v
        w1 = np.exp(lw1 - logsumexp(lw1))
        ess1 = 1.0 / float(np.sum(w1**2))

        # 1. Moment-matched global component from Stage-1 importance weights
        mu_mm = np.sum(w1[:, None] * X1_v, axis=0)
        xc_mm = X1_v - mu_mm
        cov_mm = (xc_mm.T * w1) @ xc_mm + 1e-2 * np.eye(dim, dtype=np.float64)
        cov_mm = _pd(1.4 * cov_mm, floor=1e-4, cap=1e4)

        # 2. Active selection of up to 2 high-discrepancy distinct centers where q_1 under-covered p
        order_acq = np.argsort(lw1)[::-1]
        active_centers: list[np.ndarray] = []
        active_covs: list[np.ndarray] = []
        best_mode_idx = int(np.argmax(log_w_modes))
        base_local_cov = _pd(covs[best_mode_idx] * 2.0 + 1e-2 * np.eye(dim), floor=1e-4, cap=1e3)
        for idx_a in order_acq:
            cand = X1_v[idx_a]
            if all(np.linalg.norm(cand - c) > 1.0 for c in active_centers):
                active_centers.append(cand.copy())
                active_covs.append(base_local_cov)
            if len(active_centers) >= 2:
                break

        # Build Stage-2 refined defensive Student-t mixture q_2
        s2_means = list(q1_means) + [mu_mm] + active_centers
        s2_covs = list(q1_covs) + [cov_mm] + active_covs
        s2_dfs = list(q1_dfs) + [5.0] + [6.0] * len(active_centers)

        # Allocate more weight to active components when Stage-1 ESS is low
        w_base_share = 0.60 if ess1 >= 0.15 * len(X1_v) else 0.40
        w_mm_share = 0.25 if ess1 >= 0.15 * len(X1_v) else 0.30
        w_act_share = max(1e-3, 1.0 - w_base_share - w_mm_share)

        base_w = q1_w * w_base_share
        act_w = [w_act_share / max(1, len(active_centers))] * len(active_centers)
        s2_weights = np.concatenate([base_w, np.array([w_mm_share]), np.array(act_w)])
        q2 = _DefensiveTMixture(
            s2_means,
            s2_covs,
            np.log(np.clip(s2_weights, 1e-12, None)),
            dfs=s2_dfs,
        )

        X2 = q2.sample_qmc(n2, seed=seed + 2002)
        lp2, sc2 = budget.value_and_grad_batch(X2)
        valid2 = np.isfinite(lp2) & np.all(np.isfinite(sc2), axis=1)
        X2_v, lp2_v, sc2_v = X2[valid2], lp2[valid2], sc2[valid2]

        # Exact Balance-Heuristic MIS across Stage 1 and Stage 2:
        # q_mix(x) = (n1 / n_tot) * q_1(x) + (n2 / n_tot) * q_2(x)
        X_all = np.concatenate([X1_v, X2_v], axis=0)
        lp_all = np.concatenate([lp1_v, lp2_v], axis=0)
        sc_all = np.concatenate([sc1_v, sc2_v], axis=0)

        n_tot = len(X1_v) + len(X2_v)
        log_alpha1 = np.log(max(len(X1_v), 1) / max(n_tot, 1))
        log_alpha2 = np.log(max(len(X2_v), 1) / max(n_tot, 1))
        lq1_all = q1.log_density(X_all)
        lq2_all = q2.log_density(X_all)
        lq_all = np.logaddexp(log_alpha1 + lq1_all, log_alpha2 + lq2_all)
    else:
        X_all, lp_all, sc_all, lq_all = X1_v, lp1_v, sc1_v, lq1_1v

    n = X_all.shape[0]
    if n == 0:
        return {
            "mean": np.zeros(dim, dtype=np.float64),
            "var": np.ones(dim, dtype=np.float64),
            "q95": np.full(dim, 1.645, dtype=np.float64),
            "log_Z": 0.0,
        }

    # --- Phase 4: Honest Unclipped log_Z, Uncapped IS Weights, and Stein CV ---
    log_w = lp_all - lq_all
    log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
    logZ_est = float(logsumexp(log_w) - np.log(n))
    if not np.isfinite(logZ_est):
        logZ_est = 0.0

    w = np.exp(log_w - logsumexp(log_w))
    w = np.where(np.isfinite(w), w, 0.0)
    w_sum = float(w.sum())
    w = (w / w_sum) if w_sum > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    A_stein = _stein_design(X_all, sc_all, dim)
    A_stein = np.where(np.isfinite(A_stein), A_stein, 0.0)

    est_mean = np.empty(dim, dtype=np.float64)
    est_var = np.empty(dim, dtype=np.float64)
    est_q95 = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        m1 = _stein_estimate(X_all[:, d], A_stein, w, dim)
        m2 = _stein_estimate(X_all[:, d] ** 2, A_stein, w, dim)
        est_mean[d] = m1
        est_var[d] = max(m2 - m1 * m1, 1e-9)
        est_q95[d] = _weighted_quantile(X_all[:, d], w, 0.95)

    est_mean = np.nan_to_num(est_mean, nan=0.0, posinf=1e6, neginf=-1e6)
    est_var = np.clip(np.nan_to_num(est_var, nan=1.0, posinf=1e6, neginf=1e-9), 1e-9, 1e6)
    est_q95 = np.nan_to_num(est_q95, nan=0.0, posinf=1e6, neginf=-1e6)

    return {
        "mean": est_mean,
        "var": est_var,
        "q95": est_q95,
        "log_Z": logZ_est,
    }
