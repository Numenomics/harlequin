"""Projection-Pursuit Bayes: a tractable, exactly normalized density approximator.

The proposal applies an orthogonal projection-pursuit rotation Q = [u, Q_perp]
followed by a lower-triangular quadratic ridge map in the rotated coordinates
y = Q^T x from latent z ~ N(0, I_d):

  y_0 = b_0 + s_0 z_0
  y_i = b_i + s_i z_i + A_i0 z_0 + C_i0 z_0^2 ,        i = 1 .. d-1
  x   = Q y

Because Q is orthogonal (|det Q| = 1) and the ridge map is lower-triangular
with positive diagonal slopes s_i > 0, the full transform is invertible with
exact analytical log-Jacobian

  log |det(dx/dz)| = sum_i log s_i.

Projection-pursuit fitting:
  1. A Laplace pass locates the MAP mu and the local Hessian H = -grad^2 log p(mu).
  2. A coordinate-free projection-pursuit search forms directional second
     derivatives of grad log p at mu (reusing the Hessian finite differences
     plus three random probes), extracts their 2D leading singular plane, and
     finds the unit direction u whose in-plane orthogonal partner minimizes the
     second-order gradient curvature norm.
  3. The orthogonal complement Q_perp is chosen to diagonalize the conditional
     precision block Q_perp^T H Q_perp, giving conditional variances sigma_i^2.
  4. MAP-centered gradient sweeps along u read off each conditional mean via the
     denoising identity  E[y_i | y_0] = y_i + sigma_i^2 d/dy_i log p_y(y),
     and a second sweep along the fitted ridge estimates the marginal (b_0, s_0)
     with exact sign b_0 = -intercept / slope.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

_LOG2PI = float(np.log(2.0 * np.pi))


def _quadratic_fit(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones_like(t), t, t * t])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef


def _orthonormal_basis_from_direction(u: np.ndarray, hess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build orthogonal Q = [u, Q_perp] where Q_perp diagonalizes Q_perp^T H Q_perp.

    Returns (Q, sigma2_perp) where sigma2_perp are the conditional variances
    along the columns of Q_perp.
    """
    dim = len(u)
    u = u / np.linalg.norm(u)
    # Build an initial orthonormal complement via QR with u in column 0.
    eye = np.eye(dim, dtype=np.float64)
    # Put the standard basis vector least aligned with u last to avoid rank drop.
    order = np.argsort(np.abs(u))
    basis = np.column_stack([u, eye[:, order[: dim - 1]]])
    q_init, _ = np.linalg.qr(basis)
    if float(np.dot(q_init[:, 0], u)) < 0.0:
        q_init[:, 0] = -q_init[:, 0]
    q_perp0 = q_init[:, 1:]

    if dim == 1:
        return q_init, np.empty(0, dtype=np.float64)

    h_perp = q_perp0.T @ hess @ q_perp0
    h_perp = 0.5 * (h_perp + h_perp.T)
    eigvals, eigvecs = np.linalg.eigh(h_perp)
    q_perp = q_perp0 @ eigvecs
    q_mat = np.column_stack([u, q_perp])
    sigma2_perp = np.clip(1.0 / np.maximum(eigvals, 1e-2), 1e-2, 25.0)
    return q_mat, sigma2_perp


def fit_proj_pursuit(target, seed: int = 0) -> dict:
    """Fit an orthogonal projection-pursuit ridge flow and return sample/log_q."""
    dim = int(target.dim)
    rng = np.random.default_rng(seed)

    # ---- 1. Laplace anchor: MAP + local Hessian ---------------------------
    def nll_and_grad(x: np.ndarray):
        lp, g = target.value_and_grad(x)
        return -float(lp), -np.asarray(g, dtype=np.float64)

    res = minimize(
        nll_and_grad,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 25, "ftol": 1e-6},
    )
    mu = np.asarray(res.x, dtype=np.float64)
    _, g_mu = target.value_and_grad(mu)
    g_mu = np.asarray(g_mu, dtype=np.float64)

    eps = 2e-2
    hess = np.empty((dim, dim), dtype=np.float64)
    d2_cols: list[np.ndarray] = []
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        gp_arr = np.asarray(gp, dtype=np.float64)
        gm_arr = np.asarray(gm, dtype=np.float64)
        hess[:, d] = -(gp_arr - gm_arr) / (2.0 * eps)
        d2_cols.append((gp_arr - 2.0 * g_mu + gm_arr) / (eps * eps))
    hess = 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(hess)
    eigvals_pd = np.maximum(eigvals, 1e-2)
    hess_pd = (eigvecs * eigvals_pd) @ eigvecs.T
    hess_inv = (eigvecs / eigvals_pd) @ eigvecs.T

    # ---- 2. Coordinate-free projection-pursuit direction search -----------
    # For a quadratic ridge target with leading axis u*, the directional second
    # derivative of grad log p at mu spans the 2D plane span(u*, c) and vanishes
    # identically along the in-plane direction orthogonal to u*.
    for _ in range(3):
        r = rng.standard_normal(dim)
        r /= max(float(np.linalg.norm(r)), 1e-12)
        _, gp = target.value_and_grad(mu + eps * r)
        _, gm = target.value_and_grad(mu - eps * r)
        d2_cols.append((np.asarray(gp, dtype=np.float64) - 2.0 * g_mu + np.asarray(gm, dtype=np.float64)) / (eps * eps))

    d2_mat = np.column_stack(d2_cols)
    u_svd, s_svd, _ = np.linalg.svd(d2_mat, full_matrices=False)
    if dim == 1 or s_svd[0] < 1e-8:
        best_u = eigvecs[:, 0].copy()
    elif len(s_svd) < 2 or s_svd[1] < 1e-10 * s_svd[0]:
        best_u = u_svd[:, 0].copy()
    else:
        s1, s2 = u_svd[:, 0], u_svd[:, 1]

        def d2_sq_norm(theta: float) -> float:
            v = -np.sin(theta) * s1 + np.cos(theta) * s2
            _, gp = target.value_and_grad(mu + eps * v)
            _, gm = target.value_and_grad(mu - eps * v)
            d2 = (np.asarray(gp, dtype=np.float64) - 2.0 * g_mu + np.asarray(gm, dtype=np.float64)) / (eps * eps)
            return float(np.dot(d2, d2))

        grid = np.linspace(0.0, np.pi, 13)[:-1]
        vals = [d2_sq_norm(float(th)) for th in grid]
        th0 = float(grid[int(np.argmin(vals))])
        step_th = np.pi / 12.0
        rmin = minimize_scalar(
            d2_sq_norm,
            bounds=(th0 - step_th, th0 + step_th),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 15},
        )
        th_star = float(rmin.x)
        best_u = np.cos(th_star) * s1 + np.sin(th_star) * s2
        best_u /= float(np.linalg.norm(best_u))

    q_mat, sigma2_perp = _orthonormal_basis_from_direction(best_u, hess_pd)
    mu_y = q_mat.T @ mu

    def grad_in_y(y: np.ndarray) -> np.ndarray:
        x = q_mat @ y
        g = np.asarray(target.value_and_grad(x)[1], dtype=np.float64)
        return q_mat.T @ g

    # ---- 3. MAP-centered gradient sweeps along the leading axis -----------
    s0_loc = float(np.clip(np.sqrt(max(float(best_u @ hess_inv @ best_u), 1e-2)), 0.3, 3.0))
    t_grid = mu_y[0] + np.linspace(-3.0 * s0_loc, 3.0 * s0_loc, 13)

    # Sweep A: vary y_0 around mu_y[0], holding y_perp at mu_y[1:].
    sweep_a = np.empty((len(t_grid), dim), dtype=np.float64)
    for k, t in enumerate(t_grid):
        y = mu_y.copy()
        y[0] = t
        sweep_a[k] = grad_in_y(y)

    quad = np.zeros((dim, 3), dtype=np.float64)
    for i in range(1, dim):
        # Exact denoising identity: E[y_i | y_0] = y_i + sigma_i^2 * d/dy_i log p_y(y).
        cond_mean_i = mu_y[i] + sigma2_perp[i - 1] * sweep_a[:, i]
        quad[i] = _quadratic_fit(t_grid, cond_mean_i)

    # Sweep B: evaluate d/dy_0 log p_y along the fitted conditional-mean ridge.
    neg_grad0 = np.empty(len(t_grid), dtype=np.float64)
    for k, t in enumerate(t_grid):
        y = np.empty(dim, dtype=np.float64)
        y[0] = t
        for i in range(1, dim):
            y[i] = quad[i, 0] + quad[i, 1] * t + quad[i, 2] * t * t
        neg_grad0[k] = -float(grad_in_y(y)[0])

    # -d/dy_0 log N(y_0; b_0, s_0^2) = (1/s_0^2) y_0 - (b_0/s_0^2)
    slope, intercept = np.polyfit(t_grid, neg_grad0, 1)
    slope_pos = max(float(slope), 1e-3)
    b0 = float(np.clip(-float(intercept) / slope_pos, mu_y[0] - 10.0 * s0_loc, mu_y[0] + 10.0 * s0_loc))
    s0 = float(np.clip(1.0 / np.sqrt(slope_pos), 0.1, 10.0))

    # ---- 4. Assemble the exact ridge-flow parameters ----------------------
    b = np.empty(dim, dtype=np.float64)
    a_lin = np.zeros(dim, dtype=np.float64)
    c_quad = np.zeros(dim, dtype=np.float64)
    s = np.empty(dim, dtype=np.float64)
    b[0], s[0] = b0, s0
    for i in range(1, dim):
        alpha, beta, gamma = quad[i]
        b[i] = alpha + beta * b0 + gamma * b0 * b0
        a_lin[i] = (beta + 2.0 * gamma * b0) * s0
        c_quad[i] = gamma * s0 * s0
        s[i] = float(np.sqrt(sigma2_perp[i - 1]))

    log_norm = -0.5 * dim * _LOG2PI - float(np.sum(np.log(s)))
    q_t = q_mat.T

    def forward(z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        y = np.empty_like(z)
        z0 = z[:, 0]
        y[:, 0] = b[0] + s[0] * z0
        if dim > 1:
            z0_sq = z0 * z0
            y[:, 1:] = (
                b[1:]
                + z0[:, None] * a_lin[1:]
                + z0_sq[:, None] * c_quad[1:]
                + z[:, 1:] * s[1:]
            )
        return y @ q_t

    def inverse_logq(x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64) @ q_mat
        z = np.empty_like(y)
        z0 = (y[:, 0] - b[0]) / s[0]
        z[:, 0] = z0
        if dim > 1:
            z0_sq = z0 * z0
            z[:, 1:] = (
                y[:, 1:]
                - b[1:]
                - z0[:, None] * a_lin[1:]
                - z0_sq[:, None] * c_quad[1:]
            ) / s[1:]
        return log_norm - 0.5 * np.sum(z * z, axis=1)

    def sample(n: int, s_seed: int = 0) -> np.ndarray:
        rz = np.random.default_rng(s_seed).standard_normal((int(n), dim))
        return forward(rz)

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return inverse_logq(arr)

    return {"sample": sample, "log_q": log_q}
