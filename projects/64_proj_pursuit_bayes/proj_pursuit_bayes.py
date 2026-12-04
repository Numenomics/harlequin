"""Projection-Pursuit Bayes: a tractable, exactly normalized density approximator.

The proposal is a sequential composition of one-dimensional ridge transforms in
the latent coordinates z ~ N(0, I_d):

  y_0 = b_0 + s_0 z_0
  y_i = b_i + s_i z_i + A_i0 z_0 + C_i0 z_0^2 ,        i = 1 .. d-1

Each step applies a monotone 1D map in z_i (slope s_i > 0) whose shift is a
quadratic ridge function of the leading projection direction z_0.  The map is
lower-triangular and invertible, with the exact analytical log-Jacobian

  log |det(dy/dz)| = sum_i log s_i.

Projection-pursuit fitting:
  1. A Laplace pass locates the mode and the local conditional variances.
  2. A discrete projection-pursuit search scores every 1D coordinate direction
     by the non-Gaussian (quadratic) structure it induces in the remaining
     coordinates' gradient responses; the winning direction becomes the
     leading projection axis.
  3. Gradient sweeps along that axis read off each conditional mean via the
     denoising identity  E[y_i | y_0] = y_i + sigma_i^2 d/dy_i log p(y),
     which is exact for the conditional-Gaussian family of skewed/correlated
     posteriors.  A second sweep fits the marginal of the leading axis.

The resulting q is an exactly normalized, invertible density with a closed-form
log_q and sampler; no stochastic importance weighting is used in the fit.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

_LOG2PI = float(np.log(2.0 * np.pi))


def _quadratic_fit(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones_like(t), t, t * t])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef


def fit_proj_pursuit(target, seed: int = 0) -> dict:
    """Fit a sequential 1D projection-pursuit ridge flow and return sample/log_q."""
    dim = int(target.dim)

    # ---- 1. Laplace anchor: MAP + local conditional variances -------------
    def nll_and_grad(x: np.ndarray):
        lp, g = target.value_and_grad(x)
        return -float(lp), -np.asarray(g, dtype=np.float64)

    res = minimize(
        nll_and_grad,
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 20, "ftol": 1e-6},
    )
    mu = np.asarray(res.x, dtype=np.float64)

    eps = 1e-2
    hess = np.empty((dim, dim), dtype=np.float64)
    for d in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[d] = eps
        _, gp = target.value_and_grad(mu + e)
        _, gm = target.value_and_grad(mu - e)
        hess[:, d] = -(gp - gm) / (2.0 * eps)
    sigma2_x = np.clip(1.0 / np.maximum(np.diag(hess), 1e-2), 0.04, 25.0)

    def grad_in_coords(x: np.ndarray, order: np.ndarray) -> np.ndarray:
        """Gradient of log p with respect to permuted coordinates y = x[order]."""
        probe = np.zeros(dim, dtype=np.float64)
        probe[order] = x
        g = target.value_and_grad(probe)[1]
        return np.asarray(g, dtype=np.float64)[order]

    # ---- 2. Projection-pursuit direction search ---------------------------
    # Score each 1D direction by the quadratic (non-Gaussian) response it
    # induces in the gradient of the other coordinates.
    t_pp = np.linspace(-2.0, 2.0, 9)
    pp_score = np.zeros(dim, dtype=np.float64)
    for j in range(dim):
        responses = np.empty((len(t_pp), dim), dtype=np.float64)
        for k, t in enumerate(t_pp):
            probe = np.zeros(dim, dtype=np.float64)
            probe[j] = t
            responses[k] = target.value_and_grad(probe)[1]
        for i in range(dim):
            if i == j:
                continue
            coef = np.polyfit(t_pp, responses[:, i], 2)
            pp_score[j] += float(coef[0] ** 2)

    j_star = int(np.argmax(pp_score))
    order = np.array([j_star] + [k for k in range(dim) if k != j_star], dtype=int)
    sigma2 = sigma2_x[order]

    # ---- 3. Gradient sweeps along the leading projection axis ------------
    t_grid = np.linspace(-3.0, 3.0, 13)

    # Sweep A: leading axis varies, all others at 0.
    sweep_a = np.empty((len(t_grid), dim), dtype=np.float64)
    for k, t in enumerate(t_grid):
        y = np.zeros(dim, dtype=np.float64)
        y[0] = t
        sweep_a[k] = grad_in_coords(y, order)

    quad = np.empty((dim, 3), dtype=np.float64)
    quad[0] = 0.0
    for i in range(1, dim):
        quad[i] = _quadratic_fit(t_grid, sigma2[i] * sweep_a[:, i])

    # Sweep B: put the other coordinates on their fitted conditional means;
    # then d log p / d y_0 = d log q0 / d y_0, fitted as a Gaussian.
    neg_grad0 = np.empty(len(t_grid), dtype=np.float64)
    for k, t in enumerate(t_grid):
        y = np.zeros(dim, dtype=np.float64)
        y[0] = t
        for i in range(1, dim):
            y[i] = quad[i, 0] + quad[i, 1] * t + quad[i, 2] * t * t
        neg_grad0[k] = -float(grad_in_coords(y, order)[0])

    slope, intercept = np.polyfit(t_grid, neg_grad0, 1)
    b0 = float(np.clip(intercept / max(slope, 1e-3), -10.0, 10.0))
    s0 = float(np.clip(1.0 / np.sqrt(max(slope, 1e-3)), 0.2, 5.0))

    # ---- 4. Assemble the exact ridge-flow parameters ----------------------
    b = np.empty(dim, dtype=np.float64)
    A = np.zeros((dim, dim), dtype=np.float64)
    C = np.zeros((dim, dim), dtype=np.float64)
    s = np.empty(dim, dtype=np.float64)
    b[0], s[0] = b0, s0
    for i in range(1, dim):
        alpha, beta, gamma = quad[i]
        b[i] = alpha + beta * b0 + gamma * b0 * b0
        A[i, 0] = (beta + 2.0 * gamma * b0) * s0
        C[i, 0] = gamma * s0 * s0
        s[i] = float(np.sqrt(sigma2[i]))

    log_norm = -0.5 * dim * _LOG2PI - float(np.sum(np.log(s)))

    def forward(z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        y = np.empty_like(z)
        y[:, 0] = b[0] + s[0] * z[:, 0]
        z0 = z[:, 0]
        for i in range(1, dim):
            y[:, i] = b[i] + A[i, 0] * z0 + C[i, 0] * (z0 * z0) + s[i] * z[:, i]
        x = np.empty_like(y)
        x[:, order] = y
        return x

    def inverse_logq(x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)[:, order]
        z = np.empty_like(y)
        z[:, 0] = (y[:, 0] - b[0]) / s[0]
        z0 = z[:, 0]
        for i in range(1, dim):
            z[:, i] = (y[:, i] - b[i] - A[i, 0] * z0 - C[i, 0] * z0 * z0) / s[i]
        return log_norm - 0.5 * np.sum(z * z, axis=1)

    def sample(n: int, s_seed: int = 0) -> np.ndarray:
        rz = np.random.default_rng(s_seed).standard_normal((int(n), dim))
        return forward(rz)

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return inverse_logq(arr)

    return {"sample": sample, "log_q": log_q}
