"""Cut-and-Project Quasicrystal Phason Integrator with Stein Control Variates (T2).

Two-stage aperiodic quasicrystal functional integrator under <= 512 evaluations:
  1. Stage 1 (Coarse Quasicrystal Reconnaissance):
     MAP + Hessian chart seeded with a 120-node Cut-and-Project quasicrystal
     burst estimates the global posterior mean & covariance (capturing skewed
     tails, curved shears, and secondary double-well shoulders that local MAP
     curvature misses).
  2. Stage 2 (Fine Superspace Cut-and-Project Phason Quasicrystal):
     Projects perp-window-selected superspace lattice vertices (coupled via
     generalized golden/metallic irrational slopes with independent uniform
     phason shifts delta_perp, delta_par and antipodal pairing +z / -z) into
     the Stage-1 global moment chart.
  3. Zero-Mean Hermite & First/Second-Order Stein Control Variates:
     Reduces variance on Z_hat via exact q-zero-mean quadratic Hermite basis
     (z_d^2 - 1) and reduces variance on posterior moments via exact p-zero-mean
     Stein score/virial identities at zero extra target calls.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtri

PHI = 0.5 * (1.0 + np.sqrt(5.0))


def _harmonious_slopes(dim: int, offset_pow: int = 0) -> np.ndarray:
    """Generalized golden-ratio Kronecker slopes in (0, 1)^dim."""
    x = 1.5
    deg = dim + 1 + offset_pow
    for _ in range(45):
        x = (1.0 + x) ** (1.0 / deg)
    return np.array([1.0 / (x ** (j + 1)) for j in range(dim)], dtype=np.float64) % 1.0


def _cut_and_project_quasicrystal_normals(
    n_pairs: int,
    dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate 2 * n_pairs antipodal Gaussian nodes from a 2D-superspace Cut-and-Project lattice."""
    alpha_par = _harmonious_slopes(dim, offset_pow=0)
    # Incommensurate perpendicular phason slopes in Q(sqrt(5), plastic)
    primes = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37], dtype=np.float64)
    alpha_perp = (np.sqrt(primes[:dim]) / PHI) % 1.0

    delta_perp = rng.uniform(0.0, 1.0, size=(dim,))
    delta_par = rng.uniform(0.0, 1.0, size=(dim,))

    accept_rate = 0.30
    half_w = 0.5 * (accept_rate ** (1.0 / dim))
    n_scan = int(np.ceil(n_pairs / accept_rate * 2.2)) + 64

    t_steps = np.arange(1, n_scan + 1, dtype=np.float64)[:, None]
    y_perp = ((delta_perp[None, :] + t_steps * alpha_perp[None, :]) % 1.0) - 0.5
    in_window = np.all(np.abs(y_perp) <= half_w, axis=-1)
    accepted_t = t_steps[in_window]

    if len(accepted_t) < n_pairs:
        perp_norm = np.max(np.abs(y_perp), axis=-1)
        keep_ord = np.argsort(perp_norm)[:n_pairs]
        accepted_t = t_steps[np.sort(keep_ord)]
    else:
        accepted_t = accepted_t[:n_pairs]

    u_par = (delta_par[None, :] + accepted_t * alpha_par[None, :]) % 1.0
    u_par = np.clip(u_par, 1e-7, 1.0 - 1e-7)
    z_plus = ndtri(u_par)
    return np.vstack([z_plus, -z_plus])


def _initial_hessian_chart(
    target: object,
    dim: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Quick L-BFGS MAP + central-difference Hessian (<= 20 + 2*D calls)."""
    best_x = np.zeros(dim, dtype=np.float64)
    best_lp = -np.inf

    def _neg_lpg(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal best_x, best_lp
        if getattr(target, "eval_count", 0) >= 20:
            return float(-best_lp), np.zeros(dim, dtype=np.float64)
        lp_arr, g_arr = target.log_prob_and_grad_batch(x_vec[None, :])
        lp_val = float(lp_arr[0])
        if lp_val > best_lp:
            best_lp = lp_val
            best_x = x_vec.copy()
        return -lp_val, -g_arr[0]

    minimize(
        _neg_lpg,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 12, "maxfun": 18, "gtol": 1e-4},
    )
    mu = best_x.copy()

    eps_h = 1e-3
    eye = np.eye(dim, dtype=np.float64)
    probes = np.vstack([mu[None, :] + eps_h * eye, mu[None, :] - eps_h * eye])
    _, grads = target.log_prob_and_grad_batch(probes)
    hess = -0.5 * ((grads[:dim] - grads[dim:]) / (2.0 * eps_h) + ((grads[:dim] - grads[dim:]) / (2.0 * eps_h)).T)

    eigvals, eigvecs = np.linalg.eigh(hess)
    safe_eigs = np.clip(eigvals, 0.30, 1e4)
    cov0 = (1.38**2) * (eigvecs * (1.0 / safe_eigs)[None, :]) @ eigvecs.T
    cov0 = 0.5 * (cov0 + cov0.T)
    chol0 = np.linalg.cholesky(cov0)
    log_det0 = float(np.sum(np.log(np.diag(chol0))))
    return mu, chol0, log_det0


def _stein_cv(
    weights: np.ndarray,
    values: np.ndarray,
    stein_basis: np.ndarray,
    ridge: float = 2e-2,
) -> float:
    raw_mean = float(np.sum(weights * values))
    h_mean = np.sum(weights[:, None] * stein_basis, axis=0)
    dh = stein_basis - h_mean[None, :]
    dv = values - raw_mean

    cov_hh = np.einsum("n,ni,nj->ij", weights, dh, dh)
    ess = 1.0 / max(float(np.sum(weights**2)), 1e-12)
    reg = (ridge + 2.5 / max(ess, 10.0)) * (np.diag(np.diag(cov_hh)) + 1e-3 * np.eye(cov_hh.shape[0]))
    cov_hf = np.sum(weights[:, None] * dh * dv[:, None], axis=0)
    beta = np.linalg.solve(cov_hh + reg, cov_hf)
    return float(raw_mean - np.dot(beta, h_mean))


def estimate_quasicrystal_functionals(
    target: object,
    dim: int,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Two-stage Cut-and-Project Quasicrystal + Hermite/Stein CV integrator."""
    rng = np.random.default_rng(seed)

    # Stage 1a: Local Hessian chart (<= 36 calls)
    mu0, chol0, log_det0 = _initial_hessian_chart(target, dim)

    # Stage 1b: Coarse 120-node quasicrystal reconnaissance to capture global skew & shoulders
    z1 = _cut_and_project_quasicrystal_normals(60, dim, rng)
    pts1 = mu0[None, :] + z1 @ chol0.T
    lq1 = -0.5 * np.sum(z1**2, axis=-1) - log_det0 - 0.5 * dim * np.log(2.0 * np.pi)
    lp1, scores1 = target.log_prob_and_grad_batch(pts1)
    lw1 = lp1 - lq1
    w1 = np.exp(lw1 - logsumexp(lw1))

    # Global moment-recentered chart (inflated 1.16x so tails are strictly mass-covered)
    mu_g = np.sum(w1[:, None] * pts1, axis=0)
    diff1 = pts1 - mu_g[None, :]
    cov_emp = np.einsum("n,ni,nj->ij", w1, diff1, diff1)
    cov0_mat = chol0 @ chol0.T
    cov_g = (1.16**2) * (0.78 * cov_emp + 0.22 * cov0_mat) + 1e-4 * np.eye(dim)
    cov_g = 0.5 * (cov_g + cov_g.T)
    chol_g = np.linalg.cholesky(cov_g)
    inv_chol_g = np.linalg.inv(chol_g)
    log_det_g = float(np.sum(np.log(np.diag(chol_g))))

    # Stage 2: Fine Cut-and-Project Phason Quasicrystal using remaining budget (~356 nodes)
    rem = getattr(target, "max_evals", 512) - getattr(target, "eval_count", 0)
    n_pairs2 = max(32, rem // 2)
    z2 = _cut_and_project_quasicrystal_normals(n_pairs2, dim, rng)
    pts2 = mu_g[None, :] + z2 @ chol_g.T
    lq2 = -0.5 * np.sum(z2**2, axis=-1) - log_det_g - 0.5 * dim * np.log(2.0 * np.pi)
    lp2, scores2 = target.log_prob_and_grad_batch(pts2)
    lw2 = lp2 - lq2

    # Zero-mean even-Hermite control variate (z_d^2 - 1) on Z_hat under Stage-2 proposal q_g
    shift_lw2 = float(np.max(lw2))
    ratios_scaled = np.exp(lw2 - shift_lw2)
    raw_z_scaled = float(np.mean(ratios_scaled))
    herm2 = z2**2 - 1.0  # E_{q_g}[z_d^2 - 1] == 0 identically!
    h2_mean = np.mean(herm2, axis=0)
    dh2 = herm2 - h2_mean[None, :]
    dr = ratios_scaled - raw_z_scaled
    cov_h2 = (dh2.T @ dh2) / len(z2) + 0.05 * np.eye(dim)
    beta_z = np.linalg.solve(cov_h2, (dh2.T @ dr) / len(z2))
    cv_z_scaled = float(raw_z_scaled - np.dot(beta_z, h2_mean))
    z_scaled_final = cv_z_scaled if (0.5 * raw_z_scaled <= cv_z_scaled <= 1.8 * raw_z_scaled) else raw_z_scaled
    log_z = float(shift_lw2 + np.log(max(z_scaled_final, 1e-300)))

    # Pool Stage 1b + Stage 2 quasicrystal nodes via deterministic-mixture AMIS weights for moments!
    all_pts = np.vstack([pts1, pts2])
    all_lp = np.concatenate([lp1, lp2])
    all_scores = np.vstack([scores1, scores2])
    n_tot = float(len(all_pts))

    inv_chol0 = np.linalg.inv(chol0)
    w_c0 = (all_pts - mu0[None, :]) @ inv_chol0.T
    lq_all_0 = -0.5 * np.sum(w_c0**2, axis=-1) - log_det0 - 0.5 * dim * np.log(2.0 * np.pi)
    w_cg = (all_pts - mu_g[None, :]) @ inv_chol_g.T
    lq_all_g = -0.5 * np.sum(w_cg**2, axis=-1) - log_det_g - 0.5 * dim * np.log(2.0 * np.pi)

    lq_mix = logsumexp(
        np.vstack(
            [
                np.log(len(pts1) / n_tot) + lq_all_0,
                np.log(len(pts2) / n_tot) + lq_all_g,
            ]
        ),
        axis=0,
    )
    lw_pool = all_lp - lq_mix
    w_pool = np.exp(lw_pool - logsumexp(lw_pool))

    centered = all_pts - mu_g[None, :]
    stein_h = np.hstack([all_scores, centered * all_scores + 1.0])

    mean_est = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        mean_est[d] = _stein_cv(w_pool, all_pts[:, d], stein_h, ridge=2e-2)

    var_est = np.empty(dim, dtype=np.float64)
    for d in range(dim):
        sq_dev = (all_pts[:, d] - mean_est[d]) ** 2
        raw_v = float(np.sum(w_pool * sq_dev))
        cv_v = _stein_cv(w_pool, sq_dev, stein_h, ridge=4e-2)
        var_est[d] = max(float(cv_v if (0.25 * raw_v <= cv_v <= 3.0 * raw_v) else raw_v), 1e-4)

    quad_vals = np.sum(all_pts**2, axis=-1) + 0.25 * np.sum(all_pts**3, axis=-1)
    quad_est = _stein_cv(w_pool, quad_vals, stein_h, ridge=3e-2)

    return {
        "log_z": log_z,
        "mean": mean_est,
        "var": var_est,
        "quad_expect": quad_est,
    }
