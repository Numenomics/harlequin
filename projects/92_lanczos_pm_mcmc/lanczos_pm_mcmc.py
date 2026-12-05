"""[MUTABLE] Schur-Deflated Block-Lanczos Correlated Pseudo-Marginal MCMC.

Replaces O(n^3) exact Cholesky log-likelihoods with a strictly positive,
matvec-only, exact unbiased GP likelihood estimator using target.matvec only
(zero target.log_prob / full-matrix Cholesky calls):

1. Deterministic Block-Lanczos Schur deflation: for any theta and frozen sketch
   S0, builds an orthonormal Krylov subspace V_r and W_r = K(theta) V_r via
   target.matvec(theta, U_k). The exact block determinant and inverse identities
   split K(theta) into the small r x r projected matrix A = V_r^T W_r and the
   well-conditioned Schur complement S = P_perp (K - W_r A^{-1} W_r^T) P_perp:
       |K|^{-1/2} = |A|^{-1/2} * |S|^{-1/2},
       y^T K^{-1} y = y_1^T A^{-1} y_1 + y_tilde^T S^{-1} y_tilde.
2. Exact quadratic form: solves S x = y_tilde with CG on S to 1e-12 relative
   residual (below float64 machine precision in the energy norm).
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
from scipy.linalg import cho_factor, cho_solve

_BLOCK_SIZE = 14     # Block-Lanczos width b (col 0 = y, cols 1..b-1 = frozen S0)
_INIT_BLOCKS = 3     # Initial Block-Lanczos steps (r = 42)
_MAX_EXTRA_BLOCKS = 2  # At most 2 extra deterministic blocks if S is spread out
_MAX_COND_S = 2.6    # Add deterministic Krylov block if 2-step S cond exceeds this
_N_PROBES = 4        # Gaussian-integral probes M for |S|^{-1/2}
_CG_TOL = 1e-12      # Relative residual tolerance for y_tilde^T S^{-1} y_tilde
_RHO_CPM = 0.95      # Crank-Nicolson correlation for auxiliary probes Z


def _apply_schur(
    target,
    theta: np.ndarray,
    vr: np.ndarray,
    wr: np.ndarray,
    a_fac: tuple[np.ndarray, bool],
    x: np.ndarray,
) -> np.ndarray:
    """Apply Schur complement S = P_perp (K - W_r A^{-1} W_r^T) P_perp to x."""
    kx = np.asarray(target.matvec(theta, x), dtype=np.float64)
    wtx = wr.T @ x
    inva_wtx = cho_solve(a_fac, wtx, check_finite=False)
    res = kx - wr @ inva_wtx
    res -= vr @ (vr.T @ res)
    return res


def _build_schur_subspace(
    target,
    theta: np.ndarray,
    y: np.ndarray,
    sketch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, bool] | None, float, float]:
    """Deterministically build orthonormal V_r, W_r = K V_r, chol(A), log|A|, alpha."""
    n = y.shape[0]
    b = min(_BLOCK_SIZE, n)
    max_r = min(n, b * (_INIT_BLOCKS + _MAX_EXTRA_BLOCKS + 1))

    v0 = np.empty((n, b), dtype=np.float64)
    v0[:, 0] = y
    if b > 1:
        v0[:, 1:] = sketch[:, : b - 1]
    u0, r0 = np.linalg.qr(v0, mode="reduced")
    if np.any(np.abs(np.diag(r0)) < 1e-12):
        cols: list[np.ndarray] = []
        for j in range(b):
            vec = v0[:, j].copy()
            for c in cols:
                vec -= float(c @ vec) * c
            nv = float(np.linalg.norm(vec))
            if nv > 1e-12:
                cols.append(vec / nv)
        for ei in range(n):
            if len(cols) >= b:
                break
            vec = np.zeros(n, dtype=np.float64)
            vec[ei] = 1.0
            for c in cols:
                vec -= float(c @ vec) * c
            nv = float(np.linalg.norm(vec))
            if nv > 1e-12:
                cols.append(vec / nv)
        u0 = np.column_stack(cols[:b])

    u_all = np.empty((n, max_r), dtype=np.float64)
    w_all = np.empty((n, max_r), dtype=np.float64)
    u_all[:, :b] = u0
    r = 0

    def _add_block() -> bool:
        nonlocal r
        bs = min(b, n - r, max_r - r)
        if bs <= 0:
            return False
        sk = slice(r, r + bs)
        uk = u_all[:, sk]
        wk = np.asarray(target.matvec(theta, uk), dtype=np.float64)
        w_all[:, sk] = wk
        r += bs
        if r >= n or r >= max_r:
            return False

        prev = u_all[:, :r]
        rem = wk - prev @ (prev.T @ wk)
        rem -= prev @ (prev.T @ rem)
        q_next, r_next = np.linalg.qr(rem, mode="reduced")
        keep = np.abs(np.diag(r_next)) > 1e-12
        next_bs = min(b, n - r, max_r - r)
        cols_next = [q_next[:, j] for j in range(bs) if keep[j]]

        src_idx = b - 1
        while len(cols_next) < next_bs and src_idx < sketch.shape[1]:
            vec = sketch[:, src_idx].copy()
            src_idx += 1
            vec -= prev @ (prev.T @ vec)
            for c in cols_next:
                vec -= float(c @ vec) * c
            nv = float(np.linalg.norm(vec))
            if nv > 1e-10:
                cols_next.append(vec / nv)
        for ei in range(n):
            if len(cols_next) >= next_bs:
                break
            vec = np.zeros(n, dtype=np.float64)
            vec[ei] = 1.0
            vec -= prev @ (prev.T @ vec)
            for c in cols_next:
                vec -= float(c @ vec) * c
            nv = float(np.linalg.norm(vec))
            if nv > 1e-10:
                cols_next.append(vec / nv)
        if not cols_next:
            return False
        used = min(len(cols_next), next_bs)
        u_all[:, r : r + used] = np.column_stack(cols_next[:used])
        return True

    for _ in range(_INIT_BLOCKS):
        if not _add_block():
            break

    extra = 0
    while True:
        vr = u_all[:, :r]
        wr = w_all[:, :r]
        a_mat = vr.T @ wr
        a_mat = 0.5 * (a_mat + a_mat.T)
        try:
            c_fac, low = cho_factor(a_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return vr, wr, None, 0.0, -1.0
        a_fac = (c_fac, low)
        ld_a = 2.0 * float(np.sum(np.log(np.diag(c_fac))))

        if r >= n:
            return vr, wr, a_fac, ld_a, 1.0

        # Deterministic 2-step Lanczos on S using next Krylov vector u_all[:, r]
        if r < max_r:
            v_probe = u_all[:, r].copy()
        else:
            v_probe = sketch[:, -1].copy()
        v_probe -= vr @ (vr.T @ v_probe)
        vp_norm = float(np.linalg.norm(v_probe))
        if vp_norm < 1e-12:
            for ei in range(n):
                cand = np.zeros(n, dtype=np.float64)
                cand[ei] = 1.0
                cand -= vr @ (vr.T @ cand)
                cn = float(np.linalg.norm(cand))
                if cn > 1e-10:
                    v_probe = cand / cn
                    break
        else:
            v_probe /= vp_norm

        w0 = _apply_schur(target, theta, vr, wr, a_fac, v_probe)
        a0 = float(v_probe @ w0)
        res0 = w0 - a0 * v_probe
        res0 -= vr @ (vr.T @ res0)
        b0 = float(np.linalg.norm(res0))
        if b0 < 1e-12:
            ev_s_min = ev_s_max = a0
        else:
            v1 = res0 / b0
            w1 = _apply_schur(target, theta, vr, wr, a_fac, v1)
            a1 = float(v1 @ w1)
            tr = a0 + a1
            disc = float(np.sqrt(max(0.0, (a0 - a1) ** 2 + 4.0 * b0 * b0)))
            ev_s_min = 0.5 * (tr - disc)
            ev_s_max = 0.5 * (tr + disc)

        if ev_s_min <= 0.0:
            if extra < _MAX_EXTRA_BLOCKS and _add_block():
                extra += 1
                continue
            return vr, wr, None, 0.0, -1.0

        if (ev_s_max / ev_s_min) <= _MAX_COND_S or extra >= _MAX_EXTRA_BLOCKS or (n - r) <= 4:
            return vr, wr, a_fac, ld_a, 0.96 * ev_s_min

        if _add_block():
            extra += 1
        else:
            return vr, wr, a_fac, ld_a, 0.96 * ev_s_min


def unbiased_gp_log_likelihood(
    target,
    theta: np.ndarray,
    y: np.ndarray,
    sketch: np.ndarray,
    z_probes: np.ndarray,
) -> float:
    """Matvec-only log of a strictly positive unbiased GP likelihood estimator.

    For any fixed theta and frozen sketch (independent of z_probes ~ N(0, I)),
    exp(unbiased_gp_log_likelihood(...)) > 0 almost surely and satisfies
    E_{z_probes}[exp(log_lik_hat)] = L(theta) with zero Cholesky calls on K.
    """
    n = y.shape[0]
    vr, wr, a_fac, ld_a, alpha = _build_schur_subspace(target, theta, y, sketch)
    if a_fac is None or alpha <= 0.0:
        return -np.inf

    r = vr.shape[1]

    # Exact quadratic form y^T K^{-1} y via Schur complement + CG on S to 1e-12
    y1 = vr.T @ y
    inva_y1 = cho_solve(a_fac, y1, check_finite=False)
    q_a = float(y1 @ inva_y1)
    if r >= n:
        ll = -0.5 * n * np.log(2.0 * np.pi) - 0.5 * ld_a - 0.5 * q_a
        return float(ll) if np.isfinite(ll) else -np.inf

    y_perp = y - vr @ y1
    wy = wr @ inva_y1
    y_tilde = y_perp - (wy - vr @ (vr.T @ wy))

    q_s = 0.0
    r_cg = y_tilde.copy()
    rr = float(r_cg @ r_cg)
    tol2 = (_CG_TOL**2) * max(float(y @ y), 1e-30)
    if rr > tol2:
        p_cg = r_cg.copy()
        for _ in range(n - r):
            sp = _apply_schur(target, theta, vr, wr, a_fac, p_cg)
            psp = float(p_cg @ sp)
            if psp <= 0.0:
                break
            step = rr / psp
            q_s += step * rr
            r_cg = r_cg - step * sp
            rr_new = float(r_cg @ r_cg)
            if rr_new <= tol2:
                break
            p_cg = r_cg + (rr_new / rr) * p_cg
            rr = rr_new
    quad = q_a + q_s

    # Strictly positive exact unbiased Gaussian-integral estimator of |S|^{-1/2}
    p_dim = n - r
    zp = z_probes - vr @ (vr.T @ z_probes)
    u_probes = zp / np.sqrt(alpha)
    ku = np.asarray(target.matvec(theta, u_probes), dtype=np.float64)
    wtu = wr.T @ u_probes
    inva_wtu = cho_solve(a_fac, wtu, check_finite=False)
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

    # Frozen deterministic sketch S0 (independent of auxiliary probes Z)
    sketch_rng = np.random.default_rng(seed + 10007)
    sketch = sketch_rng.normal(0.0, 1.0, size=(n_obs, max(_BLOCK_SIZE + 8, 24)))

    thetas = rng.normal(0.0, 0.3, size=(n_chains, dim))
    z_aux = rng.normal(0.0, 1.0, size=(n_chains, n_obs, _N_PROBES))
    log_posts = np.array(
        [
            float(target.log_prior(thetas[c]))
            + unbiased_gp_log_likelihood(target, thetas[c], y, sketch, z_aux[c])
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
                target, prop_theta, y, sketch, prop_z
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
