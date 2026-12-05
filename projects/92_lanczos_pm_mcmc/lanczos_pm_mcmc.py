"""[MUTABLE] Schur-Deflated Block-Lanczos Correlated Pseudo-Marginal MCMC.

Replaces O(n^3) exact Cholesky log-likelihoods with a strictly positive,
matvec-only, exact unbiased GP likelihood estimator using target.matvec only
(zero target.log_prob / full-matrix Cholesky calls):

1. Deterministic Block-Lanczos Schur deflation: for any theta and frozen sketch
   S0, builds a machine-precision orthonormal Krylov subspace V_r and
   W_r = K(theta) V_r via target.matvec(theta, U_k) using rank-revealing SVD
   with full double reorthogonalization. Exact Schur-complement identities split
   K(theta) into the small r x r projected matrix A = V_r^T W_r and the Schur
   complement S = P_perp (K - W_r A^{-1} W_r^T) P_perp:
       |K|^{-1/2} = |A|^{-1/2} * |S|^{-1/2},
       y^T K^{-1} y = y_1^T A^{-1} y_1 + y_tilde^T S^{-1} y_tilde.
2. Exact quadratic form: solves S x = y_tilde with full-reorthogonalized Lanczos
   tridiagonal solve on range(V_r)^perp, checking the exact residual norm
   beta_k |z_k| <= 1e-12 * ||y|| (guaranteed exact termination in <= n - r steps
   even at extreme condition numbers).
3. Strictly positive unbiased determinant estimator: for any alpha > 0 chosen
   deterministically from (theta, S0) and M standard normal auxiliary probes
   Z ~ N(0, I_{n x M}), projecting u_j = alpha^{-1/2} P_perp z_j gives
       X_j = alpha^{-(n-r)/2} exp(-0.5 * (u_j^T S u_j - ||P_perp z_j||^2)) > 0,
   which satisfies E_Z[X_j] = |S|^{-1/2} identically (exact Gaussian integral,
   zero Jensen bias, zero truncation bias, strictly positive almost surely).
   Averaging M probes yields hat_L(theta, Z) > 0 with E_Z[hat_L(theta, Z)] = L(theta).
4. Correlated Pseudo-Marginal MCMC (Deligiannidis, Doucet, Pitt 2018): evolves
   (theta, Z) jointly with symmetric Gaussian proposals on theta and
   N(0, I)-reversible Crank-Nicolson updates Z' = rho Z + sqrt(1 - rho^2) eta.
   Warmup adapts pooled proposal covariance and scale, then freezes all tuning
   parameters before production sampling so the stationary marginal is exact (T2).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor
from scipy.linalg.lapack import dpotrs

_BLOCK_SIZE = 12        # Block-Lanczos width b (col 0 = y, cols 1..b-1 = frozen S0)
_INIT_BLOCKS = 3        # Initial Block-Lanczos steps (r = 36)
_MAX_EXTRA_BLOCKS = 2   # At most 2 extra deterministic blocks if S is spread out
_MAX_COND_S = 3.2       # Add deterministic Krylov block if 2-step S cond exceeds this
_N_PROBES = 4           # Gaussian-integral probes M for |S|^{-1/2}
_CG_TOL = 1e-12         # Relative residual tolerance for y_tilde^T S^{-1} y_tilde
_RHO_CPM = 0.95         # Crank-Nicolson correlation for auxiliary probes Z


def _cho_solve_fast(
    c_fac: np.ndarray,
    b: np.ndarray,
    d_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Solve (D L L^T D) x = b directly via LAPACK dpotrs."""
    if d_scale is None:
        x, _ = dpotrs(c_fac, b, lower=1)
        return x
    sc = d_scale[:, None] if b.ndim == 2 else d_scale
    x, _ = dpotrs(c_fac, b / sc, lower=1)
    return x / sc


def _apply_schur(
    target,
    theta: np.ndarray,
    vr: np.ndarray,
    wr: np.ndarray,
    c_fac: np.ndarray,
    d_scale: np.ndarray | None,
    x: np.ndarray,
) -> np.ndarray:
    """Apply Schur complement S = P_perp (K - W_r A^{-1} W_r^T) P_perp to x."""
    kx = np.asarray(target.matvec(theta, x), dtype=np.float64)
    wtx = wr.T @ x
    inva_wtx = _cho_solve_fast(c_fac, wtx, d_scale)
    res = kx - wr @ inva_wtx
    res -= vr @ (vr.T @ res)
    return res


def _orthonormal_block(
    cand: np.ndarray,
    prev: np.ndarray | None,
    sketch: np.ndarray,
    sketch_start: int,
    target_cols: int,
) -> np.ndarray:
    """Rank-revealing SVD orthonormalization against prev, with deterministic padding."""
    n = cand.shape[0]
    mat = cand.copy()
    if prev is not None and prev.shape[1] > 0:
        mat -= prev @ (prev.T @ mat)
        mat -= prev @ (prev.T @ mat)

    cols: list[np.ndarray] = []
    if mat.size > 0:
        # Fast path: QR with condition check; fall back to rank-revealing SVD when rank-deficient.
        q_try, r_try = np.linalg.qr(mat, mode="reduced")
        r_diag = np.abs(np.diag(r_try))
        r_max = float(np.max(r_diag)) if r_diag.size > 0 else 0.0
        if (
            q_try.shape[1] >= target_cols
            and r_max > 1e-11
            and float(np.min(r_diag[:target_cols])) > max(1e-11, 1e-9 * r_max)
        ):
            q = q_try[:, :target_cols]
            if prev is None or prev.shape[1] == 0:
                return q
            overlap = prev.T @ q
            if float(np.max(np.abs(overlap))) < 1e-12:
                return q
            q = q - prev @ overlap
            q, r_q2 = np.linalg.qr(q, mode="reduced")
            if float(np.min(np.abs(np.diag(r_q2)))) > 0.5:
                return q

        u_svd, s_svd, _ = np.linalg.svd(mat, full_matrices=False)
        tol = max(1e-11, 1e-10 * float(s_svd[0])) if s_svd.size > 0 else 1e-11
        n_keep = min(target_cols, int(np.sum(s_svd > tol)))
        if n_keep > 0:
            q = u_svd[:, :n_keep]
            if prev is not None and prev.shape[1] > 0:
                q = q - prev @ (prev.T @ q)
                q = q - prev @ (prev.T @ q)
            q, r_q = np.linalg.qr(q, mode="reduced")
            valid = np.abs(np.diag(r_q)) > 0.5
            if int(np.sum(valid)) == target_cols:
                return q
            cols = [q[:, j] for j in range(n_keep) if valid[j]]

    def _try_append(raw: np.ndarray) -> None:
        vec = raw.copy()
        if prev is not None and prev.shape[1] > 0:
            vec -= prev @ (prev.T @ vec)
            vec -= prev @ (prev.T @ vec)
        for c in cols:
            vec -= float(c @ vec) * c
        for c in cols:
            vec -= float(c @ vec) * c
        nv = float(np.linalg.norm(vec))
        if nv > 1e-8:
            cols.append(vec / nv)

    idx = sketch_start
    while len(cols) < target_cols and idx < sketch.shape[1]:
        _try_append(sketch[:, idx])
        idx += 1

    for ei in range(n):
        if len(cols) >= target_cols:
            break
        unit = np.zeros(n, dtype=np.float64)
        unit[ei] = 1.0
        _try_append(unit)

    if not cols:
        return np.empty((n, 0), dtype=np.float64)
    return np.column_stack(cols[:target_cols])


def _build_schur_subspace(
    target,
    theta: np.ndarray,
    y: np.ndarray,
    sketch: np.ndarray,
    u0_cached: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, float, float]:
    """Deterministically build orthonormal V_r, W_r = K V_r, L_A, d_scale, log|A|, alpha."""
    n = y.shape[0]
    b = min(_BLOCK_SIZE, n)
    max_r = min(n, b * (_INIT_BLOCKS + _MAX_EXTRA_BLOCKS + 1))

    if u0_cached is not None:
        u0 = u0_cached
    else:
        v0 = np.empty((n, b), dtype=np.float64)
        v0[:, 0] = y
        if b > 1:
            v0[:, 1:] = sketch[:, : b - 1]
        u0 = _orthonormal_block(v0, None, sketch, b - 1, b)

    u_all = np.empty((n, max_r), dtype=np.float64)
    w_all = np.empty((n, max_r), dtype=np.float64)
    b0_cols = u0.shape[1]
    u_all[:, :b0_cols] = u0
    r = 0
    avail_r = b0_cols

    def _add_block() -> bool:
        nonlocal r, avail_r
        bs = min(b, avail_r - r, n - r, max_r - r)
        if bs <= 0:
            return False
        sk = slice(r, r + bs)
        uk = u_all[:, sk]
        wk = np.asarray(target.matvec(theta, uk), dtype=np.float64)
        w_all[:, sk] = wk
        r += bs
        if r >= n or r >= max_r:
            return False

        next_bs = min(b, n - r, max_r - r)
        u_next = _orthonormal_block(wk, u_all[:, :r], sketch, b - 1, next_bs)
        if u_next.shape[1] == 0:
            return False
        used = u_next.shape[1]
        u_all[:, r : r + used] = u_next
        avail_r = r + used
        return True

    for _ in range(_INIT_BLOCKS):
        if not _add_block():
            break

    extra = 0
    rotated = False
    while True:
        vr = u_all[:, :r]
        wr = w_all[:, :r]
        a_mat = vr.T @ wr
        a_mat = 0.5 * (a_mat + a_mat.T)
        d_scale: np.ndarray | None = None
        try:
            c_fac, _ = cho_factor(a_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return vr, wr, None, None, 0.0, -1.0
        c_diag = np.diag(c_fac)
        ld_a = 2.0 * float(np.sum(np.log(c_diag)))

        # If A is severely ill-conditioned (cond(A) > 1e6), rotate V_r into its
        # Ritz eigenbasis and re-evaluate W_r = K V_r with diagonal equilibration
        # so dominant modes do not swamp small-eigenvalue matvec precision.
        if not rotated and float(np.max(c_diag)) > 1e3 * float(np.min(c_diag)):
            rotated = True
            _, vec_a = np.linalg.eigh(a_mat)
            # Order largest Ritz modes first so QR preserves exact separation from noise modes
            vr_rot, _ = np.linalg.qr(vr @ vec_a[:, ::-1], mode="reduced")
            wr_rot = np.asarray(target.matvec(theta, vr_rot), dtype=np.float64)
            u_all[:, :r] = vr_rot
            w_all[:, :r] = wr_rot
            vr = u_all[:, :r]
            wr = w_all[:, :r]
            a_mat = vr.T @ wr
            a_mat = 0.5 * (a_mat + a_mat.T)
            d_scale = np.sqrt(np.maximum(np.diag(a_mat), 1e-30))
            a_eq = a_mat / np.outer(d_scale, d_scale)
            a_eq = 0.5 * (a_eq + a_eq.T)
            try:
                c_fac, _ = cho_factor(a_eq, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return vr, wr, None, None, 0.0, -1.0
            ld_a = 2.0 * float(np.sum(np.log(np.diag(c_fac))) + np.sum(np.log(d_scale)))

        if r >= n:
            return vr, wr, c_fac, d_scale, ld_a, 1.0

        # Deterministic 2-step Lanczos on S using next orthonormal direction
        if r < avail_r:
            v_probe = u_all[:, r].copy()
        else:
            v_probe = _orthonormal_block(sketch[:, -1:], vr, sketch, 0, 1)[:, 0]
        v_probe -= vr @ (vr.T @ v_probe)
        vp_norm = float(np.linalg.norm(v_probe))
        if vp_norm < 1e-10:
            v_probe = _orthonormal_block(np.empty((n, 0)), vr, sketch, 0, 1)[:, 0]
        else:
            v_probe /= vp_norm

        w0 = _apply_schur(target, theta, vr, wr, c_fac, d_scale, v_probe)
        a0 = float(v_probe @ w0)
        res0 = w0 - a0 * v_probe
        res0 -= vr @ (vr.T @ res0)
        b0 = float(np.linalg.norm(res0))
        if b0 < 1e-12:
            ev_s_min = ev_s_max = a0
        else:
            v1 = res0 / b0
            w1 = _apply_schur(target, theta, vr, wr, c_fac, d_scale, v1)
            a1 = float(v1 @ w1)
            tr = a0 + a1
            disc = float(np.sqrt(max(0.0, (a0 - a1) ** 2 + 4.0 * b0 * b0)))
            ev_s_min = 0.5 * (tr - disc)
            ev_s_max = 0.5 * (tr + disc)

        if ev_s_min <= 0.0:
            if extra < _MAX_EXTRA_BLOCKS and _add_block():
                extra += 1
                rotated = False
                continue
            return vr, wr, None, None, 0.0, -1.0

        if (ev_s_max / ev_s_min) <= _MAX_COND_S or extra >= _MAX_EXTRA_BLOCKS or (n - r) <= 4:
            return vr, wr, c_fac, d_scale, ld_a, 0.96 * ev_s_min

        if _add_block():
            extra += 1
            rotated = False
        else:
            return vr, wr, c_fac, d_scale, ld_a, 0.96 * ev_s_min


def _solve_schur_quad_exact(
    target,
    theta: np.ndarray,
    vr: np.ndarray,
    wr: np.ndarray,
    c_fac: np.ndarray,
    d_scale: np.ndarray | None,
    y_tilde: np.ndarray,
    y_norm: float,
) -> float:
    """Compute y_tilde^T S^{-1} y_tilde via full-reorthogonalized Lanczos on S.

    Maintains strict orthogonality against both V_r and all prior Lanczos vectors
    Q_k (using DGKS selective double reorthogonalization) so the tridiagonal
    solve converges to exact residual <= _CG_TOL * ||y|| within at most n - r
    steps even under extreme ill-conditioning.
    """
    n, r = vr.shape
    p_dim = n - r
    yt = y_tilde - vr @ (vr.T @ y_tilde)
    yt -= vr @ (vr.T @ yt)
    yt_norm = float(np.linalg.norm(yt))
    tol = _CG_TOL * max(y_norm, 1e-15)
    if yt_norm <= tol or p_dim <= 0:
        return 0.0

    q_basis = np.empty((n, p_dim), dtype=np.float64)
    q_basis[:, 0] = yt / yt_norm

    # Incremental LDL^T factorization of symmetric tridiagonal T_{k+1}:
    # c_0 = ||y_tilde||, c_k = -l_{k-1} c_{k-1}, q_s = sum(c_j^2 / d_j),
    # exact residual norm ||S x_{k+1} - y_tilde|| = b_k * |c_k / d_k|.
    q_s = 0.0
    d_prev = 0.0
    b_prev = 0.0
    c_cur = yt_norm
    for k in range(p_dim):
        q_k = q_basis[:, k]
        w = _apply_schur(target, theta, vr, wr, c_fac, d_scale, q_k)
        a_k = float(q_k @ w)

        if k == 0:
            d_k = a_k
        else:
            l_prev = b_prev / d_prev
            d_k = a_k - b_prev * l_prev
            c_cur = -l_prev * c_cur
        if d_k <= 0.0:
            break
        z_last = c_cur / d_k
        q_s += c_cur * z_last

        # Full reorthogonalization against V_r and Q[:, :k+1] with DGKS second pass
        w -= a_k * q_k
        if k > 0:
            w -= b_prev * q_basis[:, k - 1]
        w_before = float(np.linalg.norm(w))
        prev_q = q_basis[:, : k + 1]
        w -= prev_q @ (prev_q.T @ w)
        w -= vr @ (vr.T @ w)
        b_k = float(np.linalg.norm(w))
        if b_k < 0.7 * w_before:
            w -= prev_q @ (prev_q.T @ w)
            w -= vr @ (vr.T @ w)
            b_k = float(np.linalg.norm(w))

        res_norm = float(b_k * abs(z_last))
        if res_norm <= tol or b_k <= 1e-14 * max(abs(a_k), 1.0) or k + 1 == p_dim:
            break
        q_basis[:, k + 1] = w / b_k
        d_prev = d_k
        b_prev = b_k

    return q_s


def unbiased_gp_log_likelihood(
    target,
    theta: np.ndarray,
    y: np.ndarray,
    sketch: np.ndarray,
    z_probes: np.ndarray,
    u0_cached: np.ndarray | None = None,
) -> float:
    """Matvec-only log of a strictly positive unbiased GP likelihood estimator.

    For any fixed theta and frozen sketch (independent of z_probes ~ N(0, I)),
    exp(unbiased_gp_log_likelihood(...)) > 0 almost surely and satisfies
    E_{z_probes}[exp(log_lik_hat)] = L(theta) with zero Cholesky calls on K.
    """
    n = y.shape[0]
    vr, wr, c_fac, d_scale, ld_a, alpha = _build_schur_subspace(
        target, theta, y, sketch, u0_cached
    )
    if c_fac is None or alpha <= 0.0:
        return -np.inf

    r = vr.shape[1]

    # Exact quadratic form y^T K^{-1} y via Schur complement + reorthogonalized Lanczos
    y1 = vr.T @ y
    inva_y1 = _cho_solve_fast(c_fac, y1, d_scale)
    q_a = float(y1 @ inva_y1)
    if r >= n:
        ll = -0.5 * n * np.log(2.0 * np.pi) - 0.5 * ld_a - 0.5 * q_a
        return float(ll) if np.isfinite(ll) else -np.inf

    y_perp = y - vr @ y1
    wy = wr @ inva_y1
    y_tilde = y_perp - (wy - vr @ (vr.T @ wy))
    q_s = _solve_schur_quad_exact(
        target, theta, vr, wr, c_fac, d_scale, y_tilde, float(np.linalg.norm(y))
    )
    quad = q_a + q_s

    # Strictly positive exact unbiased Gaussian-integral estimator of |S|^{-1/2}
    p_dim = n - r
    zp = z_probes - vr @ (vr.T @ z_probes)
    u_probes = zp / np.sqrt(alpha)
    ku = np.asarray(target.matvec(theta, u_probes), dtype=np.float64)
    wtu = wr.T @ u_probes
    inva_wtu = _cho_solve_fast(c_fac, wtu, d_scale)
    usu = np.sum(u_probes * ku, axis=0) - np.sum(wtu * inva_wtu, axis=0)
    z2 = np.sum(zp * zp, axis=0)

    log_x = -0.5 * p_dim * np.log(alpha) - 0.5 * (usu - z2)
    mx = float(np.max(log_x))
    log_inv_sqrt_s = mx + float(np.log(np.mean(np.exp(log_x - mx))))

    ll = -0.5 * n * np.log(2.0 * np.pi) - 0.5 * ld_a + log_inv_sqrt_s - 0.5 * quad
    return float(ll) if np.isfinite(ll) else -np.inf


def run_chains(
    target,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 150,
    n_samples: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Run matvec-only Correlated Pseudo-Marginal MCMC on SpatialGPTarget."""
    rng = np.random.default_rng(seed)
    y = np.asarray(target.y, dtype=np.float64)
    n_obs = y.shape[0]
    chains = np.zeros((n_chains, n_samples, dim), dtype=np.float64)

    # Frozen deterministic sketch S0 and initial orthonormal block U0 (independent of Z)
    sketch_rng = np.random.default_rng(seed + 10007)
    sketch = sketch_rng.normal(0.0, 1.0, size=(n_obs, max(_BLOCK_SIZE + 8, 24)))
    b = min(_BLOCK_SIZE, n_obs)
    v0 = np.empty((n_obs, b), dtype=np.float64)
    v0[:, 0] = y
    if b > 1:
        v0[:, 1:] = sketch[:, : b - 1]
    u0_cached = _orthonormal_block(v0, None, sketch, b - 1, b)

    thetas = rng.normal(0.0, 0.3, size=(n_chains, dim))
    z_aux = rng.normal(0.0, 1.0, size=(n_chains, n_obs, _N_PROBES))
    log_posts = np.array(
        [
            float(target.log_prior(thetas[c]))
            + unbiased_gp_log_likelihood(target, thetas[c], y, sketch, z_aux[c], u0_cached)
            for c in range(n_chains)
        ],
        dtype=np.float64,
    )

    scale = 2.38 / np.sqrt(max(dim, 1)) * 0.55
    chol = np.eye(dim, dtype=np.float64)
    warm_hist = np.zeros((n_chains, n_warmup, dim), dtype=np.float64)
    rho = _RHO_CPM
    sqrt_1m_rho2 = float(np.sqrt(1.0 - rho * rho))
    total = n_warmup + n_samples

    # Lockstep warmup adapts pooled covariance and step scale, then freezes both
    for it in range(total):
        acc_sum = 0.0
        for c in range(n_chains):
            prop_theta = thetas[c] + scale * (chol @ rng.normal(size=dim))
            prop_z = rho * z_aux[c] + sqrt_1m_rho2 * rng.normal(size=(n_obs, _N_PROBES))
            prop_lp = float(target.log_prior(prop_theta)) + unbiased_gp_log_likelihood(
                target, prop_theta, y, sketch, prop_z, u0_cached
            )
            log_a = prop_lp - log_posts[c]
            if np.isfinite(log_a) and np.log(rng.uniform()) < log_a:
                thetas[c] = prop_theta
                z_aux[c] = prop_z
                log_posts[c] = prop_lp
                acc_sum += 1.0

            if it < n_warmup:
                warm_hist[c, it] = thetas[c]
            else:
                chains[c, it - n_warmup] = thetas[c]

        if it < n_warmup:
            mean_acc = acc_sum / n_chains
            scale *= float(np.exp(0.10 * (mean_acc - 0.30)))
            scale = float(np.clip(scale, 1e-3, 3.0))

            if it in (n_warmup // 3 - 1, (2 * n_warmup) // 3 - 1):
                start = max(15, it // 3)
                pooled = warm_hist[:, start : it + 1, :].reshape(-1, dim)
                if pooled.shape[0] > dim + 10:
                    emp_cov = np.cov(pooled.T)
                    if emp_cov.ndim == 0:
                        emp_cov = np.array([[float(emp_cov)]])
                    reg = 0.03 * float(np.trace(emp_cov) / dim + 1e-4) * np.eye(dim)
                    cov = 0.5 * (emp_cov + emp_cov.T) + reg
                    try:
                        chol = np.linalg.cholesky(cov)
                        scale = 2.38 / np.sqrt(max(dim, 1))
                    except np.linalg.LinAlgError:
                        pass

    return chains
