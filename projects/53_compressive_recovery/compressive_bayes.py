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

    # OMP sparse recovery: sweep sparsity level k along the OMP path using holdout BIC
    _, omp_order = _omp(Phi_tmp, ytr, max_terms=p, ridge=1e-3)
    k_min = min(2 * dim + 1, len(omp_order))
    k_max = max(k_min, min(len(omp_order), max(2 * dim + 2, (3 * p) // 4)))
    n_va = len(yva)

    def _val_mse_and_bic(mask: np.ndarray) -> tuple[float, float]:
        mu_t, _, Prec_t, _, _ = _fit_subset(xtr, ytr, dim, mask)
        lq_va = _gaussian_logpdf(xva, mu_t, Prec_t, 0.0)
        off = float(np.mean(yva - lq_va))
        mse = float(np.mean((yva - (lq_va + off)) ** 2))
        k_terms = int(np.sum(mask))
        bic = n_va * float(np.log(max(mse, 1e-12))) + k_terms * float(np.log(n_va))
        return mse, bic

    best_omp_bic = np.inf
    omp_mask = diag_mask.copy()
    best_k_omp = int(np.sum(diag_mask))
    for k in range(k_min, k_max + 1):
        cand_mask = np.zeros(p, dtype=bool)
        cand_mask[omp_order[:k]] = True
        _, bic_k = _val_mse_and_bic(cand_mask)
        if bic_k < best_omp_bic:
            best_omp_bic = bic_k
            omp_mask = cand_mask
            best_k_omp = k

    candidates = [
        ("diag", diag_mask),
        ("omp", omp_mask),
        ("full", full_mask),
    ]

    # Score candidates by holdout MSE & BIC; prefer sparser model unless improvement is strong
    scored = []
    for name_c, mask in candidates:
        mse, bic = _val_mse_and_bic(mask)
        scored.append((name_c, mse, bic, mask))

    diag_mse = [m for n, m, _, _ in scored if n == "diag"][0]
    best_name, best_mse, _, best_mask = min(scored, key=lambda t: t[2])
    if best_name != "diag" and best_mse > 0.75 * diag_mse:
        best_name, best_mse, best_mask = "diag", diag_mse, diag_mask

    # Refit on full data with chosen structure
    mu, cov, Prec, log_norm, selected = _fit_subset(x_pts, y_lp, dim, best_mask)
    max_terms_local = min(p, max(2 * dim + 1, best_k_omp))

    def _design_ess(lq_vals: np.ndarray) -> float:
        lw = y_lp - lq_vals
        lw = lw - float(np.max(lw))
        w = np.exp(lw)
        s = float(np.sum(w))
        if s <= 0.0:
            return 0.0
        w /= s
        return float(1.0 / np.sum(w * w))

    # --- Try to detect bimodality using design residuals (no extra evals) ---
    use_mixture = False
    mu2, cov2, Prec2, log_norm2 = mu, cov, Prec, log_norm
    w2 = 0.0

    lq1 = _gaussian_logpdf(x_pts, mu, Prec, log_norm)
    base_ess = _design_ess(lq1)
    resid = y_lp - lq1

    def _try_second_mode(center_pt: np.ndarray, w_clip: tuple[float, float]) -> None:
        nonlocal use_mixture, mu2, cov2, Prec2, log_norm2, w2
        dlocal = np.sum((x_pts - center_pt[None, :]) ** 2, axis=-1)
        local_mask = dlocal < np.quantile(dlocal, 0.35)
        if np.sum(local_mask) < max(20, 2 * dim + 5):
            return
        xl = x_pts[local_mask]
        yl = y_lp[local_mask]
        try:
            c_mu2, c_cov2, c_Prec2, c_ln2, _ = _fit_gaussian_omp(
                xl, yl, dim, max_terms=max_terms_local
            )
            sep = float(np.sqrt(np.sum(((c_mu2 - mu) @ Prec) * (c_mu2 - mu))))
            if sep <= 1.0:
                return
            # Weight by evaluating the two modes (2 extra evals)
            lp1 = float(target.log_prob_batch(mu.reshape(1, -1))[0])
            lp2 = float(target.log_prob_batch(c_mu2.reshape(1, -1))[0])
            _, ld1 = np.linalg.slogdet(cov)
            _, ld2 = np.linalg.slogdet(c_cov2)
            logw1 = lp1 + 0.5 * ld1
            logw2 = lp2 + 0.5 * ld2
            m = max(logw1, logw2)
            ww1 = np.exp(logw1 - m)
            ww2 = np.exp(logw2 - m)
            c_w2 = float(np.clip(ww2 / (ww1 + ww2), w_clip[0], w_clip[1]))
            lq2_all = _gaussian_logpdf(x_pts, c_mu2, c_Prec2, c_ln2)
            a = np.log1p(-c_w2) + lq1
            b = np.log(c_w2) + lq2_all
            mm = np.maximum(a, b)
            lq_mix = mm + np.log(np.exp(a - mm) + np.exp(b - mm))
            if _design_ess(lq_mix) > 1.05 * base_ess:
                mu2, cov2, Prec2, log_norm2, w2 = c_mu2, c_cov2, c_Prec2, c_ln2, c_w2
                use_mixture = True
        except np.linalg.LinAlgError:
            use_mixture = False

    # Look for a cluster of high-logp points far from mu that are underpredicted
    dmah = np.sum(((x_pts - mu[None, :]) @ np.linalg.cholesky(Prec)) ** 2, axis=-1)
    far = dmah > 2.0
    if np.any(far):
        idx_far = np.where(far)[0]
        cand = idx_far[np.argmax(y_lp[idx_far])]
        if resid[cand] > 1.0 and y_lp[cand] > np.max(y_lp) - 3.0:
            _try_second_mode(x_pts[cand], (0.1, 0.9))

    # Fallback: probe principal positive residual mass
    if not use_mixture:
        pos = resid > np.quantile(resid, 0.85)
        if np.sum(pos) >= dim + 2:
            rpts = x_pts[pos]
            rmean = np.average(rpts, axis=0, weights=np.maximum(resid[pos], 1e-6))
            sep = float(np.sqrt(np.sum(((rmean - mu) @ Prec) * (rmean - mu))))
            if sep > 1.2:
                _try_second_mode(rmean, (0.15, 0.85))

    def sample(n: int, s: int = 0) -> np.ndarray:
        r = np.random.default_rng(s)
        if not use_mixture or w2 <= 0.0 or w2 >= 1.0:
            return _sample_gaussian(r, mu, cov, n)
        n2 = int(r.binomial(n, w2))
        n1 = n - n2
        parts = []
        if n1 > 0:
            parts.append(_sample_gaussian(r, mu, cov, n1))
        if n2 > 0:
            parts.append(_sample_gaussian(r, mu2, cov2, n2))
        out = np.vstack(parts)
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
