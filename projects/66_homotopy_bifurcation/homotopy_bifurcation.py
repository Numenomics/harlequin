"""Homotopy continuation / bifurcation solver for Project 66.

Paradigm: temperature/convexity homotopy from a broad Gaussian reference to the
target log-density, with multi-branch predictor-corrector tracking, curvature-
based bifurcation splitting, Newton polishing, mode deduplication, and a full-
covariance Laplace Gaussian mixture with exact normalized log_q.
"""

from __future__ import annotations

import numpy as np


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def _safe_cholesky(S: np.ndarray) -> np.ndarray:
    """Cholesky with diagonal jitter for numerical safety."""
    S = _sym(np.asarray(S, dtype=np.float64))
    d = S.shape[0]
    jitter = 1e-9
    for _ in range(10):
        try:
            return np.linalg.cholesky(S + jitter * np.eye(d))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    # Last resort: eigen clip
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, 1e-6)
    return np.linalg.cholesky(_sym((V * w) @ V.T) + 1e-6 * np.eye(d))


def _logdet_from_chol(L: np.ndarray) -> float:
    return 2.0 * float(np.sum(np.log(np.diag(L))))


def _solve_chol(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    y = np.linalg.solve(L, b)
    return np.linalg.solve(L.T, y)


def _hess_logp(target, x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Full Hessian of log_p via central differences of gradients."""
    d = x.size
    H = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        dx = np.zeros(d, dtype=np.float64)
        dx[i] = eps
        g_p = np.asarray(target.grad_log_prob(x + dx), dtype=np.float64)
        g_m = np.asarray(target.grad_log_prob(x - dx), dtype=np.float64)
        H[:, i] = (g_p - g_m) / (2.0 * eps)
    return _sym(H)


def _grad_hess_homotopy(target, x: np.ndarray, t: float, s0: float, eps: float = 1e-3):
    """Gradient and Hessian of H(x,t) = (1-t)*(-0.5||x||^2/s0^2) + t*log_p(x)."""
    # Use value_and_grad for the log_p part? caller may want lp too; separate.
    g_lp = np.asarray(target.grad_log_prob(x), dtype=np.float64)
    g = (1.0 - t) * (-x / (s0 * s0)) + t * g_lp
    # Hessian of log_p
    Hp = _hess_logp(target, x, eps=eps)
    H = (1.0 - t) * (-(1.0 / (s0 * s0)) * np.eye(x.size)) + t * Hp
    return g, _sym(H)


def _newton_corrector(target, x: np.ndarray, t: float, s0: float, steps: int = 4) -> tuple[np.ndarray, float]:
    """Newton-like corrector on homotopy H(x,t). Returns (x, H_value_est)."""
    d = x.size
    x = x.copy()
    lp = -np.inf
    for _ in range(steps):
        try:
            lp, g_lp = target.value_and_grad(x)
        except Exception:
            break
        g_lp = np.asarray(g_lp, dtype=np.float64)
        g = (1.0 - t) * (-x / (s0 * s0)) + t * g_lp
        # Damped Newton step using homotopy Hessian approximation via diag+full when cheap.
        # For cost control, use gradient-preconditioned step with curvature from secant-ish diag.
        # But we want genuine Newton feel: compute full Hessian only at selected times.
        # Here use a PSD-stabilized diagonal curvature estimate from gradient differences.
        # Simpler: gradient ascent with adaptive damping.
        gnorm = float(np.linalg.norm(g))
        if not np.isfinite(gnorm) or gnorm < 1e-7:
            break
        # step size: conservative for stability
        step = 0.15 / (1.0 + 0.3 * gnorm)
        x_new = x + step * g
        if not np.all(np.isfinite(x_new)):
            break
        x = x_new
    # final lp
    try:
        lp = float(target.log_prob(x))
    except Exception:
        pass
    return x, lp


def _newton_polish(target, x: np.ndarray, steps: int = 12) -> tuple[np.ndarray, float]:
    """Newton polish on log_p with full Hessian."""
    d = x.size
    x = x.copy()
    lp = -np.inf
    for _ in range(steps):
        try:
            lp, g = target.value_and_grad(x)
        except Exception:
            break
        g = np.asarray(g, dtype=np.float64)
        if not np.all(np.isfinite(g)):
            break
        gnorm = float(np.linalg.norm(g))
        if gnorm < 1e-6:
            break
        # Full Newton step on log_p: solve (-H) delta = g
        try:
            H = _hess_logp(target, x, eps=5e-4)
        except Exception:
            # fallback gradient step
            x = x + 0.05 * g
            continue
        negH = _sym(-H)
        # regularize to PD
        eigmin = float(np.min(np.linalg.eigvalsh(negH)))
        if eigmin < 1e-4:
            negH = negH + (1e-4 - eigmin) * np.eye(d)
        try:
            L = _safe_cholesky(negH)
            delta = _solve_chol(L, g)
        except Exception:
            delta = g / (np.linalg.norm(g) + 1e-8)
        # backtracking line-like damping
        alpha = 1.0
        accepted = False
        for _bt in range(6):
            x_new = x + alpha * delta
            if not np.all(np.isfinite(x_new)):
                alpha *= 0.5
                continue
            try:
                lp_new = float(target.log_prob(x_new))
            except Exception:
                alpha *= 0.5
                continue
            if np.isfinite(lp_new) and lp_new >= lp - 1.0:
                x = x_new
                lp = lp_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            # small gradient step
            x = x + 0.01 * g
    try:
        lp = float(target.log_prob(x))
    except Exception:
        lp = -np.inf
    return x, lp


def _dedupe(points: np.ndarray, lps: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return points, lps
    order = np.argsort(-lps)
    keep_pts = []
    keep_lps = []
    for idx in order:
        p = points[idx]
        if not np.all(np.isfinite(p)):
            continue
        if all(np.linalg.norm(p - c) > tol for c in keep_pts):
            keep_pts.append(p)
            keep_lps.append(float(lps[idx]))
    if not keep_pts:
        best = int(np.argmax(lps))
        return points[best : best + 1], lps[best : best + 1]
    return np.asarray(keep_pts, dtype=np.float64), np.asarray(keep_lps, dtype=np.float64)


def _full_cov_laplace(target, center: np.ndarray, lp: float) -> tuple[np.ndarray, float]:
    """Return (covariance, log_evidence_term) for full-covariance Laplace."""
    d = center.size
    try:
        H = _hess_logp(target, center, eps=5e-4)
    except Exception:
        # fallback diagonal
        scales = np.ones(d) * 0.5
        cov = np.diag(scales * scales)
        sign, logdet = np.linalg.slogdet(cov)
        return cov, float(lp + 0.5 * logdet)
    negH = _sym(-H)
    # Regularize to PD
    eigvals, eigvecs = np.linalg.eigh(negH)
    floor = 1e-3
    eigvals_clipped = np.maximum(eigvals, floor)
    negH_pd = _sym((eigvecs * eigvals_clipped) @ eigvecs.T)
    try:
        L_prec = _safe_cholesky(negH_pd)
        # Cov = inv(negH_pd)
        cov = np.linalg.inv(negH_pd)
        cov = _sym(cov)
        # ensure PD
        L_cov = _safe_cholesky(cov)
        logdet_cov = _logdet_from_chol(L_cov)
    except Exception:
        diag = 1.0 / np.maximum(eigvals_clipped, 1e-3)
        cov = np.diag(diag)
        logdet_cov = float(np.sum(np.log(np.maximum(diag, 1e-12))))
    log_ev = float(lp + 0.5 * logdet_cov)
    return cov, log_ev


def _local_cov_from_samples(target, center: np.ndarray, lp: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Cheap fallback: diagonal covariance from local gradient curvature."""
    d = center.size
    scales = np.ones(d, dtype=np.float64)
    eps = 1e-3
    for i in range(d):
        dx = np.zeros(d)
        dx[i] = eps
        try:
            g_p = np.asarray(target.grad_log_prob(center + dx), dtype=np.float64)
            g_m = np.asarray(target.grad_log_prob(center - dx), dtype=np.float64)
            h_dd = -(g_p[i] - g_m[i]) / (2.0 * eps)
        except Exception:
            h_dd = 1.0
        scales[i] = 1.0 / np.sqrt(max(float(h_dd), 0.2))
    cov = np.diag(scales * scales)
    logdet = float(np.sum(np.log(scales * scales)))
    return cov, float(lp + 0.5 * logdet)


def fit_homotopy_mixture(
    target,
    seed: int = 0,
    n_samples: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Discover modes via homotopy continuation/bifurcation and return (samples, exact_log_q)."""
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    s0 = 2.5  # reference Gaussian scale

    # --- Homotopy schedule ---
    t_schedule = np.linspace(0.0, 1.0, 9)

    # --- Initialize branches from reference N(0, s0^2 I) (t=0 maximizer is 0 but we seed many) ---
    n_branches = max(24, 3 * dim)
    branches = rng.normal(0.0, s0, size=(n_branches, dim))
    # include origin
    branches[0] = 0.0
    # a few spread-out points
    branches[1 : min(1 + dim, n_branches)] = np.eye(dim)[: min(dim, n_branches - 1)] * s0
    branch_lps = np.full(n_branches, -np.inf, dtype=np.float64)

    def homotopy_val_and_grad(x: np.ndarray, t: float):
        lp, g_lp = target.value_and_grad(x)
        g_lp = np.asarray(g_lp, dtype=np.float64)
        val = (1.0 - t) * (-0.5 * float(np.dot(x, x)) / (s0 * s0)) + t * float(lp)
        grad = (1.0 - t) * (-x / (s0 * s0)) + t * g_lp
        return val, grad, float(lp)

    def corrector(x: np.ndarray, t: float, steps: int = 4, lr: float = 0.12) -> tuple[np.ndarray, float]:
        x = x.copy()
        m = np.zeros(dim)
        v = np.zeros(dim)
        lp = -np.inf
        for it in range(1, steps + 1):
            try:
                _, g, lp = homotopy_val_and_grad(x, t)
            except Exception:
                break
            if not np.all(np.isfinite(g)):
                break
            # Adam-like ascent on homotopy objective
            m = 0.8 * m + 0.2 * g
            v = 0.95 * v + 0.05 * (g * g)
            mhat = m / (1.0 - 0.8**it)
            vhat = v / (1.0 - 0.95**it)
            step = lr * mhat / (np.sqrt(vhat) + 1e-8)
            x_new = x + step
            if not np.all(np.isfinite(x_new)):
                break
            x = np.clip(x_new, -8.0, 8.0)
        return x, lp

    max_branches = 48

    # --- Multi-branch predictor-corrector continuation ---
    for ti, t in enumerate(t_schedule):
        # predictor: identity (x stays), corrector: ascend H(x,t)
        steps = 8 if (ti == 0 or ti == len(t_schedule) - 1) else 5
        lr = 0.18 if t < 0.5 else 0.12
        new_branches = []
        new_lps = []
        for i in range(len(branches)):
            x, lp = corrector(branches[i], t, steps=steps, lr=lr)
            new_branches.append(x)
            new_lps.append(lp)
        branches = np.asarray(new_branches, dtype=np.float64)
        branch_lps = np.asarray(new_lps, dtype=np.float64)

        # --- Bifurcation splitting (curvature / perturbation) ---
        # At selected t values, probe curvature and split along weak/unstable directions.
        if t in (0.25, 0.5, 0.75, 1.0):
            # dedupe first to avoid redundant work
            branches, branch_lps = _dedupe(branches, branch_lps, tol=0.6)
            candidates = []
            cand_lps = []
            # limit how many branches we probe for cost
            probe_order = np.argsort(-branch_lps)[: min(len(branches), 12)]
            for idx in probe_order:
                x = branches[idx]
                # Hessian of homotopy (or log_p near t=1)
                try:
                    if t >= 0.999:
                        Hp = _hess_logp(target, x, eps=5e-4)
                        Hh = Hp
                    else:
                        # homotopy Hessian: (1-t)*(-I/s0^2) + t*Hp
                        Hp = _hess_logp(target, x, eps=1e-3)
                        Hh = (1.0 - t) * (-(1.0 / (s0 * s0)) * np.eye(dim)) + t * Hp
                except Exception:
                    continue
                eigvals, eigvecs = np.linalg.eigh(_sym(-Hh))  # negative Hessian eigenvalues
                # positive eigval means locally concave (good mode direction)
                # small/negative eigval in -H means flat or convex direction => bifurcation/saddle
                for j in range(min(2, dim)):
                    ev = float(eigvals[j])  # smallest
                    if ev < 0.5:  # weak curvature / unstable direction: split
                        vdir = eigvecs[:, j]
                        scale = 0.8 if t < 1.0 else 0.6
                        for sign in (+1.0, -1.0):
                            x_new = x + sign * scale * vdir
                            x_new = x_new + rng.normal(0.0, 0.05, size=dim)
                            x_new, lp_new = corrector(x_new, t, steps=4, lr=0.1)
                            candidates.append(x_new)
                            cand_lps.append(lp_new)
            # also random perturbation branches (exploration / branching perturbations)
            n_rand = 6
            for _ in range(n_rand):
                base = branches[int(rng.integers(0, len(branches)))]
                x_new = base + rng.normal(0.0, 1.0, size=dim)
                x_new, lp_new = corrector(x_new, t, steps=4, lr=0.1)
                candidates.append(x_new)
                cand_lps.append(lp_new)

            if candidates:
                all_pts = np.vstack([branches, np.asarray(candidates, dtype=np.float64)])
                all_lps = np.concatenate([branch_lps, np.asarray(cand_lps, dtype=np.float64)])
                branches, branch_lps = _dedupe(all_pts, all_lps, tol=0.6)
                # keep pool bounded
                if len(branches) > max_branches:
                    order = np.argsort(-branch_lps)[:max_branches]
                    branches = branches[order]
                    branch_lps = branch_lps[order]
        else:
            # light dedupe
            branches, branch_lps = _dedupe(branches, branch_lps, tol=0.6)

    # --- Final polishing at t=1 (Newton/L-BFGS-like Newton) ---
    branches, branch_lps = _dedupe(branches, branch_lps, tol=0.7)
    # add a few fresh random starts polished directly (safety net)
    for _ in range(8):
        x0 = rng.normal(0.0, 2.0, size=dim)
        x0, lp0 = corrector(x0, 1.0, steps=10, lr=0.12)
        branches = np.vstack([branches, x0[None, :]])
        branch_lps = np.concatenate([branch_lps, [lp0]])
    branches, branch_lps = _dedupe(branches, branch_lps, tol=0.7)

    # polish top candidates with Newton
    order = np.argsort(-branch_lps)
    branches = branches[order][: max(16, 2 * dim)]
    branch_lps = branch_lps[order][: len(branches)]

    polished = []
    polished_lps = []
    for i in range(len(branches)):
        try:
            x_p, lp_p = _newton_polish(target, branches[i], steps=8)
        except Exception:
            x_p, lp_p = branches[i], float(branch_lps[i])
        if not np.isfinite(lp_p):
            # try to evaluate
            try:
                lp_p = float(target.log_prob(x_p))
            except Exception:
                lp_p = -np.inf
        polished.append(x_p)
        polished_lps.append(lp_p)

    polished = np.asarray(polished, dtype=np.float64)
    polished_lps = np.asarray(polished_lps, dtype=np.float64)
    # remove non-finite
    ok = np.isfinite(polished_lps) & np.all(np.isfinite(polished), axis=1)
    if not np.any(ok):
        # fallback: use branches
        polished = branches
        try:
            polished_lps = np.asarray(target.log_prob_batch(polished), dtype=np.float64)
        except Exception:
            polished_lps = np.full(len(polished), -1e6)
        ok = np.isfinite(polished_lps)
    polished = polished[ok]
    polished_lps = polished_lps[ok]

    centers, center_lps = _dedupe(polished, polished_lps, tol=0.9)
    # cap to reasonable number (no prior mode count, but avoid degenerate huge mixtures)
    if len(centers) > 32:
        order = np.argsort(-center_lps)[:32]
        centers = centers[order]
        center_lps = center_lps[order]

    # ensure we have center lps from target (consistent)
    try:
        center_lps = np.asarray(target.log_prob_batch(centers), dtype=np.float64)
    except Exception:
        pass

    k = len(centers)
    if k == 0:
        # emergency fallback
        centers = rng.normal(0.0, 1.0, size=(1, dim))
        center_lps = np.asarray(target.log_prob_batch(centers), dtype=np.float64)
        k = 1

    # --- Full-covariance Laplace mixture ---
    covs = []
    log_evs = []
    for i in range(k):
        try:
            cov, log_ev = _full_cov_laplace(target, centers[i], float(center_lps[i]))
        except Exception:
            cov, log_ev = _local_cov_from_samples(target, centers[i], float(center_lps[i]), rng)
        # ensure PD
        cov = _sym(cov)
        dcov = np.diag(cov)
        if not np.all(np.isfinite(dcov)) or np.any(dcov <= 0):
            cov = np.eye(dim) * 0.25
            sign, ld = np.linalg.slogdet(cov)
            log_ev = float(center_lps[i]) + 0.5 * ld
        covs.append(cov)
        log_evs.append(float(log_ev))

    log_evs = np.asarray(log_evs, dtype=np.float64)
    # stabilize weights
    log_evs = np.where(np.isfinite(log_evs), log_evs, np.min(log_evs[np.isfinite(log_evs)]) - 100.0 if np.any(np.isfinite(log_evs)) else -1e6)
    log_w = log_evs - _logsumexp(log_evs, axis=0)
    weights = np.exp(log_w)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    if np.sum(weights) <= 0:
        weights = np.ones(k) / k
    else:
        weights = weights / np.sum(weights)

    # --- Sample from exact normalized Gaussian mixture ---
    comp_idx = rng.choice(k, size=n_samples, p=weights)
    samples = np.zeros((n_samples, dim), dtype=np.float64)
    # precompute choleskys
    chols = []
    for i in range(k):
        chols.append(_safe_cholesky(covs[i]))
    z = rng.normal(0.0, 1.0, size=(n_samples, dim))
    for i in range(k):
        mask = comp_idx == i
        n_i = int(np.sum(mask))
        if n_i == 0:
            continue
        samples[mask] = centers[i] + z[mask] @ chols[i].T

    # --- Exact normalized mixture log_q(samples) ---
    log_q = _mixture_logpdf(samples, centers, covs, weights)
    # safety: replace non-finite
    if not np.all(np.isfinite(log_q)):
        # fallback to diagonal computation
        bad = ~np.isfinite(log_q)
        log_q[bad] = -1e6

    return samples, log_q


def _mixture_logpdf(samples: np.ndarray, centers: np.ndarray, covs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    n = samples.shape[0]
    k = len(centers)
    comp = np.empty((n, k), dtype=np.float64)
    for j in range(k):
        cov = _sym(np.asarray(covs[j], dtype=np.float64))
        L = _safe_cholesky(cov)
        diff = samples - centers[j]
        sol = np.linalg.solve(L, diff.T).T  # (n, d)
        maha = np.sum(sol * sol, axis=1)
        logdet = _logdet_from_chol(L)
        log_norm = -0.5 * centers.shape[1] * np.log(2.0 * np.pi) - 0.5 * logdet
        comp[:, j] = np.log(max(float(weights[j]), 1e-300)) + log_norm - 0.5 * maha
    return _logsumexp(comp, axis=-1)
