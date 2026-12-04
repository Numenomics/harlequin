"""Compressive Recovery: gradient-free sparse quadratic log-density fit + IS.

Fits a log-density surrogate by sparse (OMP) recovery on a full-quadratic basis,
yielding a normalized Gaussian (or 2-component Gaussian mixture when bimodality
is detected). Zero gradients, <= 976 evals for fitting (1024 reserved for IS).
"""

from __future__ import annotations

import numpy as np


def _build_quad_basis(x: np.ndarray, dim: int):
    """Return (Phi, quad_index_map) for [1, x_i, -0.5*x_i*x_j i<=j]."""
    n = x.shape[0]
    cols = [np.ones(n)]
    # linear
    for i in range(dim):
        cols.append(x[:, i])
    # quadratic
    quad_idx = []
    for i in range(dim):
        for j in range(i, dim):
            if i == j:
                cols.append(-0.5 * x[:, i] * x[:, j])
            else:
                cols.append(-x[:, i] * x[:, j])
            quad_idx.append((i, j))
    return np.column_stack(cols), quad_idx


def _omp(Phi: np.ndarray, y: np.ndarray, max_terms: int, ridge: float = 1e-3):
    """Orthogonal Matching Pursuit with ridge-stabilized solve."""
    n, p = Phi.shape
    # normalize columns for selection
    col_norm = np.linalg.norm(Phi, axis=0)
    col_norm = np.where(col_norm > 1e-12, col_norm, 1.0)
    Pn = Phi / col_norm[None, :]

    residual = y.copy()
    selected: list[int] = []
    for _ in range(min(max_terms, p)):
        corr = Pn.T @ residual
        # don't reselect
        corr[selected] = 0.0
        j = int(np.argmax(np.abs(corr)))
        if abs(corr[j]) < 1e-10:
            break
        if j not in selected:
            selected.append(j)
        # least squares on selected
        Ps = Phi[:, selected]
        gram = Ps.T @ Ps + ridge * np.eye(len(selected))
        rhs = Ps.T @ y
        try:
            c = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            c = np.linalg.lstsq(Ps, y, rcond=None)[0]
        residual = y - Ps @ c
        # early stop if residual small
        if np.std(residual) < 1e-6 * (np.std(y) + 1e-12):
            break

    if not selected:
        return np.zeros(p), selected
    Ps = Phi[:, selected]
    gram = Ps.T @ Ps + ridge * np.eye(len(selected))
    rhs = Ps.T @ y
    try:
        c = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        c = np.linalg.lstsq(Ps, y, rcond=None)[0]
    coeffs = np.zeros(p)
    coeffs[selected] = c
    return coeffs, selected


def _coeffs_to_gaussian(coeffs: np.ndarray, dim: int, quad_idx, x_center: np.ndarray):
    """Convert quadratic coefficients to (mu, cov, Prec, log_norm)."""
    b = coeffs[1 : 1 + dim].copy()
    q = coeffs[1 + dim :]

    Prec = np.zeros((dim, dim), dtype=np.float64)
    for k, (i, j) in enumerate(quad_idx):
        Prec[i, j] = q[k]
        Prec[j, i] = q[k]

    # Ensure positive definite
    eigvals, eigvecs = np.linalg.eigh(Prec)
    eigvals = np.maximum(eigvals, 0.05)
    Prec = (eigvecs * eigvals[None, :]) @ eigvecs.T

    try:
        mu = np.linalg.solve(Prec, b)
    except np.linalg.LinAlgError:
        mu = x_center.copy()

    mu = np.clip(mu, x_center - 5.0, x_center + 5.0)

    cov = np.linalg.inv(Prec)
    cov = 0.5 * (cov + cov.T)
    ev, evec = np.linalg.eigh(cov)
    ev = np.clip(ev, 1e-3, 36.0)
    cov = (evec * ev[None, :]) @ evec.T
    Prec = np.linalg.inv(cov)

    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        cov = np.eye(dim)
        Prec = np.eye(dim)
        logdet = 0.0
    log_norm = -0.5 * dim * np.log(2.0 * np.pi) - 0.5 * logdet
    return mu, cov, Prec, log_norm


def _gaussian_logpdf(x: np.ndarray, mu: np.ndarray, Prec: np.ndarray, log_norm: float) -> np.ndarray:
    z = x - mu[None, :]
    qf = np.sum((z @ Prec) * z, axis=-1)
    return log_norm - 0.5 * qf


def _sample_gaussian(rng: np.random.Generator, mu: np.ndarray, cov: np.ndarray, n: int) -> np.ndarray:
    return rng.multivariate_normal(mu, cov, size=n)


def _fit_gaussian_omp(x_pts: np.ndarray, y_lp: np.ndarray, dim: int, max_terms: int):
    Phi, quad_idx = _build_quad_basis(x_pts, dim)
    coeffs, selected = _omp(Phi, y_lp, max_terms=max_terms, ridge=1e-3)
    mu, cov, Prec, log_norm = _coeffs_to_gaussian(coeffs, dim, quad_idx, np.mean(x_pts, axis=0))
    return mu, cov, Prec, log_norm, selected


def _fit_subset(x_pts: np.ndarray, y_lp: np.ndarray, dim: int, col_mask: np.ndarray):
    """Least-squares fit on an explicit basis subset."""
    Phi, quad_idx = _build_quad_basis(x_pts, dim)
    cols = np.where(col_mask)[0]
    if len(cols) == 0:
        cols = np.array([0])
    Ps = Phi[:, cols]
    ridge = 1e-3
    gram = Ps.T @ Ps + ridge * np.eye(len(cols))
    rhs = Ps.T @ y_lp
    try:
        c = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        c = np.linalg.lstsq(Ps, y_lp, rcond=None)[0]
    coeffs = np.zeros(Phi.shape[1])
    coeffs[cols] = c
    mu, cov, Prec, log_norm = _coeffs_to_gaussian(coeffs, dim, quad_idx, np.mean(x_pts, axis=0))
    return mu, cov, Prec, log_norm, list(cols)


def fit_compressive_bayes(target, seed: int = 0) -> dict:
    """Fit a gradient-free compressive density surrogate and return normalized sampler."""
    dim = int(target.dim)
    rng = np.random.default_rng(seed)

    # Design set: 768 points, uniform like baseline (stable coverage)
    n_fit = 768
    x_pts = rng.uniform(-2.5, 2.5, size=(n_fit, dim))
    y_lp = np.asarray(target.log_prob_batch(x_pts), dtype=np.float64)

    # Compressive recovery: choose structure by holdout MSE (no extra target evals)
    n_train = int(0.75 * n_fit)
    xtr, ytr = x_pts[:n_train], y_lp[:n_train]
    xva, yva = x_pts[n_train:], y_lp[n_train:]

    Phi_tmp, quad_idx = _build_quad_basis(xtr, dim)
    p = Phi_tmp.shape[1]
    # diagonal mask: const + linear + diagonal quadratics only
    diag_mask = np.zeros(p, dtype=bool)
    diag_mask[0] = True
    for i in range(dim):
        diag_mask[1 + i] = True
    for k, (i, j) in enumerate(quad_idx):
        if i == j:
            diag_mask[1 + dim + k] = True
    full_mask = np.ones(p, dtype=bool)

    # OMP sparse mask (from train)
    full_cap = p
    omp_coeffs, omp_sel = _omp(Phi_tmp, ytr, max_terms=full_cap, ridge=1e-3)
    omp_mask = np.zeros(p, dtype=bool)
    omp_mask[omp_sel] = True
    if not np.any(omp_mask):
        omp_mask = diag_mask.copy()

    candidates = [
        ("diag", diag_mask),
        ("omp", omp_mask),
        ("full", full_mask),
    ]

    # Score candidates; prefer diagonal unless a richer model gives strong evidence
    scored = []
    for name_c, mask in candidates:
        mu_t, cov_t, Prec_t, log_norm_t, sel_t = _fit_subset(xtr, ytr, dim, mask)
        lq_va = _gaussian_logpdf(xva, mu_t, Prec_t, 0.0)
        off = np.mean(yva - lq_va)
        mse = float(np.mean((yva - (lq_va + off)) ** 2))
        scored.append((name_c, mse, mask, sel_t))

    diag_mse = [m for n, m, _, _ in scored if n == "diag"][0]
    best_name, best_mse, best_mask, _ = min(scored, key=lambda t: t[1])
    # Compressive/sparse preference: keep diagonal unless improvement is substantial
    if best_name != "diag" and best_mse > 0.75 * diag_mse:
        best_name, best_mse, best_mask = "diag", diag_mse, diag_mask

    # Refit on full data with chosen structure
    mu, cov, Prec, log_norm, selected = _fit_subset(x_pts, y_lp, dim, best_mask)

    # --- Try to detect bimodality using design residuals (no extra evals) ---
    use_mixture = False
    mu2, cov2, Prec2, log_norm2 = mu, cov, Prec, log_norm
    w2 = 0.0

    lq1 = _gaussian_logpdf(x_pts, mu, Prec, log_norm)
    resid = y_lp - lq1

    # look for a cluster of high-logp points far from mu that are underpredicted
    dmah = np.sum(((x_pts - mu[None, :]) @ np.linalg.cholesky(Prec)) ** 2, axis=-1)
    far = dmah > 2.0
    if np.any(far):
        idx_far = np.where(far)[0]
        # candidate: far point with highest y_lp
        cand = idx_far[np.argmax(y_lp[idx_far])]
        if resid[cand] > 1.0 and y_lp[cand] > np.max(y_lp) - 3.0:
            # local fit around candidate
            dlocal = np.sum((x_pts - x_pts[cand][None, :]) ** 2, axis=-1)
            local_mask = dlocal < np.quantile(dlocal, 0.35)
            if np.sum(local_mask) >= max(20, 2 * dim + 5):
                xl = x_pts[local_mask]
                yl = y_lp[local_mask]
                try:
                    mu2, cov2, Prec2, log_norm2, _ = _fit_gaussian_omp(xl, yl, dim, max_terms=max_terms)
                    sep = float(np.sqrt(np.sum(((mu2 - mu) @ Prec) * (mu2 - mu))))
                    if sep > 1.0:
                        # weight by evaluating the two modes (2 extra evals)
                        lp1 = float(target.log_prob_batch(mu.reshape(1, -1))[0])
                        lp2 = float(target.log_prob_batch(mu2.reshape(1, -1))[0])
                        s1, ld1 = np.linalg.slogdet(cov)
                        s2, ld2 = np.linalg.slogdet(cov2)
                        logw1 = lp1 + 0.5 * ld1
                        logw2 = lp2 + 0.5 * ld2
                        m = max(logw1, logw2)
                        ww1 = np.exp(logw1 - m)
                        ww2 = np.exp(logw2 - m)
                        w2 = float(np.clip(ww2 / (ww1 + ww2), 0.1, 0.9))
                        use_mixture = True
                except Exception:
                    use_mixture = False

    # Extra refinement: if no mixture, try a 1D axis bimodality probe on x0-like direction
    # using residual structure. Skip if budget tight; we used 768 (+2 maybe).
    # Instead, do a cheap second-mode search by reflecting mu along principal residual direction.
    if not use_mixture:
        # find direction of largest positive residual mass
        pos = resid > np.quantile(resid, 0.85)
        if np.sum(pos) >= dim + 2:
            rpts = x_pts[pos]
            rmean = np.average(rpts, axis=0, weights=np.maximum(resid[pos], 1e-6))
            sep = float(np.sqrt(np.sum(((rmean - mu) @ Prec) * (rmean - mu))))
            if sep > 1.2:
                # try local fit
                dlocal = np.sum((x_pts - rmean[None, :]) ** 2, axis=-1)
                local_mask = dlocal < np.quantile(dlocal, 0.35)
                if np.sum(local_mask) >= max(20, 2 * dim + 5):
                    xl = x_pts[local_mask]
                    yl = y_lp[local_mask]
                    try:
                        mu2, cov2, Prec2, log_norm2, _ = _fit_gaussian_omp(xl, yl, dim, max_terms=max_terms)
                        sep2 = float(np.sqrt(np.sum(((mu2 - mu) @ Prec) * (mu2 - mu))))
                        if sep2 > 1.0:
                            lp1 = float(target.log_prob_batch(mu.reshape(1, -1))[0])
                            lp2 = float(target.log_prob_batch(mu2.reshape(1, -1))[0])
                            s1, ld1 = np.linalg.slogdet(cov)
                            s2, ld2 = np.linalg.slogdet(cov2)
                            logw1 = lp1 + 0.5 * ld1
                            logw2 = lp2 + 0.5 * ld2
                            m = max(logw1, logw2)
                            ww1 = np.exp(logw1 - m)
                            ww2 = np.exp(logw2 - m)
                            w2 = float(np.clip(ww2 / (ww1 + ww2), 0.15, 0.85))
                            use_mixture = True
                    except Exception:
                        use_mixture = False

    def sample(n: int, s: int = 0) -> np.ndarray:
        r = np.random.default_rng(s)
        if not use_mixture or w2 <= 0.0 or w2 >= 1.0:
            return _sample_gaussian(r, mu, cov, n)
        n2 = int(np.round(w2 * n))
        n1 = n - n2
        s1 = _sample_gaussian(r, mu, cov, n1)
        s2 = _sample_gaussian(r, mu2, cov2, n2)
        out = np.vstack([s1, s2])
        r.shuffle(out)
        return out

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        lq1 = _gaussian_logpdf(arr, mu, Prec, log_norm)
        if not use_mixture or w2 <= 0.0 or w2 >= 1.0:
            return lq1
        lq2 = _gaussian_logpdf(arr, mu2, Prec2, log_norm2)
        a = np.log1p(-w2) + lq1
        b = np.log(w2) + lq2
        m = np.maximum(a, b)
        return m + np.log(np.exp(a - m) + np.exp(b - m))

    return {"sample": sample, "log_q": log_q}
