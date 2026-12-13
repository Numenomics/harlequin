"""[MUTABLE] Learned Perturb-and-MAP with exact implicit-diff Jacobian IS for 97_perturb_map.

Learns a strictly convex surrogate energy E_phi(x) = E_tilde(S^{-1}(x - mu)) whose
perturbed argmin x*(eta) = argmin_x [E_phi(x) - eta^T x] is a global bijection with
exact closed-form inverse eta = grad E_phi(x) and exact implicit-differentiation
Jacobian log |det d eta / d x| = log |det H_{E_phi}(x)|.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


def _softplus(u: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, u)


def _sigmoid(u: np.ndarray) -> np.ndarray:
    pos = u >= 0.0
    out = np.empty_like(u, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-u[pos]))
    ez = np.exp(u[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _psi_derivs(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convex ridge basis psi(u) = 0.5 * softplus(u)^2 and its 1st, 2nd, 3rd derivatives."""
    s = _softplus(u)
    sig = _sigmoid(u)
    s1 = sig * (1.0 - sig)
    psi0 = 0.5 * s * s
    psi1 = s * sig
    psi2 = sig * sig + s * s1
    psi3 = s1 * (3.0 * sig + s * (1.0 - 2.0 * sig))
    return psi0, psi1, psi2, psi3


def _student_t_logpdf(z: np.ndarray, df: float) -> np.ndarray:
    """Log density of standard multivariate Student-t(0, I_d, df)."""
    d = z.shape[-1]
    r2 = np.sum(z * z, axis=-1)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
    )
    return c - 0.5 * (df + d) * np.log1p(r2 / df)


def _student_t_grad_logpdf(z: np.ndarray, df: float) -> np.ndarray:
    d = z.shape[-1]
    r2 = np.sum(z * z, axis=-1, keepdims=True)
    return -((df + d) / (df + r2)) * z


def _sample_student_t(rng: np.random.Generator, n: int, d: int, df: float) -> np.ndarray:
    g = rng.normal(0.0, 1.0, size=(n, d))
    chi2 = rng.chisquare(df, size=(n, 1))
    return g / np.sqrt(chi2 / df)


def _probe_posterior(target, dim: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Collect importance-weighted exploratory posterior draws using target oracle."""
    def neg_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = target.value_and_grad(x)
        return -lp, -grad

    res = minimize(
        neg_obj,
        np.zeros(dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 60},
    )
    mu0 = np.asarray(res.x, dtype=np.float64)

    # Full finite-difference Hessian at MAP
    eps = 1e-4
    hess = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[j] = eps
        _, gp = target.value_and_grad(mu0 + e)
        _, gm = target.value_and_grad(mu0 - e)
        hess[:, j] = -(gp - gm) / (2.0 * eps)
    hess = 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(hess)
    eigvals = np.clip(eigvals, 0.15, 1e3)
    cov0 = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    chol0 = np.linalg.cholesky(cov0 + 1e-6 * np.eye(dim))

    # Round 1: wide Student-t IS around MAP
    n1 = 1500
    df1 = 4.0
    scale1 = 1.4
    z1 = _sample_student_t(rng, n1, dim, df1)
    x1 = mu0[None, :] + (z1 @ chol0.T) * scale1
    log_q1 = _student_t_logpdf(z1, df1) - np.sum(np.log(np.diag(chol0))) - dim * np.log(scale1)
    log_p1 = target.log_prob_batch(x1)
    lw1 = log_p1 - log_q1
    w1 = np.exp(lw1 - logsumexp(lw1))

    mu1 = w1 @ x1
    diff1 = x1 - mu1[None, :]
    cov1 = (diff1 * w1[:, None]).T @ diff1 + 1e-3 * np.eye(dim)
    chol1 = np.linalg.cholesky(cov1)

    # Round 2: adapted Student-t IS around weighted mean/cov
    n2 = 2000
    df2 = 5.0
    scale2 = 1.15
    z2 = _sample_student_t(rng, n2, dim, df2)
    x2 = mu1[None, :] + (z2 @ chol1.T) * scale2
    log_q2 = _student_t_logpdf(z2, df2) - np.sum(np.log(np.diag(chol1))) - dim * np.log(scale2)
    log_p2 = target.log_prob_batch(x2)
    lw2 = log_p2 - log_q2
    w2 = np.exp(lw2 - logsumexp(lw2))

    # Resample 256 walkers and run short preconditioned MALA for clean training samples
    n_walkers = 256
    idx = rng.choice(n2, size=n_walkers, replace=True, p=w2)
    x_cur = x2[idx].copy()
    lp_cur, g_cur = target.value_and_grad_batch(x_cur)

    # Update whitening matrix from round 2
    mu2 = w2 @ x2
    diff2 = x2 - mu2[None, :]
    cov2 = (diff2 * w2[:, None]).T @ diff2 + 1e-3 * np.eye(dim)
    chol2 = np.linalg.cholesky(cov2)

    step = 0.45 / (dim ** (1.0 / 6.0))
    collected = []
    n_steps = 24
    for t in range(n_steps):
        # Preconditioned MALA in whitened coords u = chol2_inv @ x
        g_u = g_cur @ chol2
        drift_u = 0.5 * (step * step) * g_u
        noise = rng.normal(0.0, 1.0, size=(n_walkers, dim))
        u_step = drift_u + step * noise
        x_prop = x_cur + u_step @ chol2.T
        lp_prop, g_prop = target.value_and_grad_batch(x_prop)

        g_u_prop = g_prop @ chol2
        fwd_diff = u_step - 0.5 * (step * step) * g_u
        rev_diff = -u_step - 0.5 * (step * step) * g_u_prop
        log_q_fwd = -0.5 * np.sum(fwd_diff * fwd_diff, axis=-1) / (step * step)
        log_q_rev = -0.5 * np.sum(rev_diff * rev_diff, axis=-1) / (step * step)

        log_acc = (lp_prop + log_q_rev) - (lp_cur + log_q_fwd)
        acc = np.log(rng.uniform(size=n_walkers)) < np.minimum(0.0, log_acc)
        x_cur[acc] = x_prop[acc]
        lp_cur[acc] = lp_prop[acc]
        g_cur[acc] = g_prop[acc]

        acc_rate = float(np.mean(acc))
        if t < 10:
            step = float(np.clip(step * np.exp(0.25 * (acc_rate - 0.57)), 0.05, 1.5))
        if t >= 12 and (t % 2 == 0):
            collected.append(x_cur.copy())

    x_train = np.vstack(collected)
    w_train = np.full(x_train.shape[0], 1.0 / x_train.shape[0], dtype=np.float64)
    return x_train, w_train


class _ConvexEnergy:
    """Strictly convex energy E_tilde(z) = 0.5 z^T A z + g0^T z + sum_k w_k psi(v_k^T z + b_k)."""

    def __init__(self, dim: int, n_units: int, df_eta: float = 12.0, eps_a: float = 0.05) -> None:
        self.dim = dim
        self.n_units = n_units
        self.df_eta = df_eta
        self.eps_a = eps_a
        self.tril_idx = np.tril_indices(dim)
        self.n_l = len(self.tril_idx[0])

    def unpack(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d, k = self.dim, self.n_units
        off = 0
        l_mat = np.zeros((d, d), dtype=np.float64)
        l_mat[self.tril_idx] = theta[off : off + self.n_l]
        off += self.n_l
        g0 = theta[off : off + d]
        off += d
        alpha = theta[off : off + k]
        off += k
        v_mat = theta[off : off + k * d].reshape(k, d)
        off += k * d
        b_vec = theta[off : off + k]
        w_vec = _softplus(alpha)
        a_mat = l_mat @ l_mat.T + self.eps_a * np.eye(d)
        return l_mat, a_mat, g0, alpha, w_vec, v_mat, b_vec

    def init_params(self, rng: np.random.Generator) -> np.ndarray:
        d, k = self.dim, self.n_units
        l0 = np.eye(d, dtype=np.float64) * np.sqrt(1.0 - self.eps_a)
        g0 = np.zeros(d, dtype=np.float64)
        alpha = np.full(k, -2.5, dtype=np.float64)
        v0 = rng.normal(0.0, 0.7 / np.sqrt(d), size=(k, d))
        b0 = rng.normal(0.0, 0.6, size=k)
        return np.concatenate([l0[self.tril_idx], g0, alpha, v0.ravel(), b0])

    def neg_log_lik_and_grad(
        self,
        theta: np.ndarray,
        z: np.ndarray,
        weights: np.ndarray,
        l2_reg: float = 1e-4,
    ) -> tuple[float, np.ndarray]:
        l_mat, a_mat, g0, alpha, w_vec, v_mat, b_vec = self.unpack(theta)
        u = z @ v_mat.T + b_vec[None, :]  # (M, K)
        _, psi1, psi2, psi3 = _psi_derivs(u)

        # Gradient eta = grad E_tilde(z): (M, d)
        eta = z @ a_mat.T + g0[None, :] + (psi1 * w_vec[None, :]) @ v_mat

        # Hessian H = A + sum_k w_k psi2_nk v_k v_k^T: (M, d, d) via BLAS matmul
        d2 = psi2 * w_vec[None, :]  # (M, K)
        v_outer = (v_mat[:, :, None] * v_mat[:, None, :]).reshape(self.n_units, self.dim * self.dim)
        h_mat = a_mat[None, :, :] + (d2 @ v_outer).reshape(-1, self.dim, self.dim)

        sign, logdet = np.linalg.slogdet(h_mat)
        if np.any(sign <= 0.0):
            return 1e12, np.zeros_like(theta)

        log_p_eta = _student_t_logpdf(eta, self.df_eta)
        obj = float(np.sum(weights * (log_p_eta + logdet)))
        reg = 0.5 * l2_reg * (np.sum(v_mat * v_mat) + np.sum(b_vec * b_vec) + np.sum(w_vec * w_vec))
        loss = -obj + reg

        # Adjoints
        r_mat = weights[:, None] * _student_t_grad_logpdf(eta, self.df_eta)  # (M, d)
        h_inv = np.linalg.inv(h_mat)  # (M, d, d)
        p_mat = weights[:, None, None] * h_inv  # (M, d, d)

        grad_g0 = np.sum(r_mat, axis=0)
        grad_a = r_mat.T @ z + np.sum(p_mat, axis=0)
        grad_l_full = (grad_a + grad_a.T) @ l_mat
        grad_l = grad_l_full[self.tril_idx]

        # c_nk = r_n^T v_k, pv_nkd = (P_n v_k)_d, q_nk = v_k^T P_n v_k
        c_mat = r_mat @ v_mat.T  # (M, K)
        # pv[n, k, i] = sum_j p_mat[n, i, j] * v_mat[k, j] = (p_mat @ v_mat.T) transposed
        pv = np.matmul(p_mat, v_mat.T).transpose(0, 2, 1)  # (M, K, d)
        q_mat = np.sum(pv * v_mat[None, :, :], axis=-1)  # (M, K)

        grad_w = np.sum(c_mat * psi1 + q_mat * psi2, axis=0)
        grad_alpha = grad_w * _sigmoid(alpha) - l2_reg * w_vec * _sigmoid(alpha)

        m_mat = (c_mat * psi2 + q_mat * psi3) * w_vec[None, :]  # (M, K)
        grad_b = np.sum(m_mat, axis=0) - l2_reg * b_vec

        grad_v = (
            (psi1 * w_vec[None, :]).T @ r_mat
            + 2.0 * np.sum(d2[:, :, None] * pv, axis=0)
            + m_mat.T @ z
            - l2_reg * v_mat
        )

        grad_theta = -np.concatenate([grad_l, grad_g0, grad_alpha, grad_v.ravel(), grad_b])
        return loss, grad_theta

    def energy_grad_hess(
        self, theta: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, a_mat, g0, _, w_vec, v_mat, b_vec = self.unpack(theta)
        u = z @ v_mat.T + b_vec[None, :]
        psi0, psi1, psi2, _ = _psi_derivs(u)
        az = z @ a_mat.T
        energy = 0.5 * np.sum(z * az, axis=-1) + z @ g0 + psi0 @ w_vec
        grad = az + g0[None, :] + (psi1 * w_vec[None, :]) @ v_mat
        d2 = psi2 * w_vec[None, :]
        v_outer = (v_mat[:, :, None] * v_mat[:, None, :]).reshape(self.n_units, self.dim * self.dim)
        hess = a_mat[None, :, :] + (d2 @ v_outer).reshape(-1, self.dim, self.dim)
        return energy, grad, hess

    def solve_perturb_map(
        self, theta: np.ndarray, eta: np.ndarray, max_iter: int = 35, tol: float = 1e-11
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve z*(eta) = argmin_z [E_tilde(z) - eta^T z] in batch via damped Newton."""
        _, a_mat, g0, _, _, _, _ = self.unpack(theta)
        z = np.linalg.solve(a_mat, (eta - g0[None, :]).T).T

        for _ in range(max_iter):
            e_cur, grad, hess = self.energy_grad_hess(theta, z)
            res = grad - eta
            max_err = float(np.max(np.abs(res)))
            if max_err < tol:
                return z, grad, hess

            # Batched Newton step: H dz = -res
            dz = -np.linalg.solve(hess, res[:, :, None])[:, :, 0]
            obj_cur = e_cur - np.sum(eta * z, axis=-1)
            slope = np.sum(res * dz, axis=-1)

            # Vectorized backtracking Armijo line search
            step = np.ones(z.shape[0], dtype=np.float64)
            active = np.max(np.abs(res), axis=-1) >= tol
            for _ in range(12):
                z_try = z + step[:, None] * dz
                e_try, _, _ = self.energy_grad_hess(theta, z_try)
                obj_try = e_try - np.sum(eta * z_try, axis=-1)
                bad = active & (obj_try > obj_cur + 1e-4 * step * slope)
                if not np.any(bad):
                    break
                step[bad] *= 0.5
            z = z + step[:, None] * dz

        _, grad, hess = self.energy_grad_hess(theta, z)
        return z, grad, hess


def fit_and_sample_perturb_map(
    target,
    dim: int,
    n_samples: int = 1500,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Learned Perturb-and-MAP convex energy and sample with exact implicit-diff log_q."""
    rng = np.random.default_rng(seed)

    # 1. Collect exploratory posterior draws
    x_train, w_train = _probe_posterior(target, dim, rng)

    # Whiten coordinates using exploratory mean & Cholesky covariance
    mu = w_train @ x_train
    diff = x_train - mu[None, :]
    cov = (diff * w_train[:, None]).T @ diff + 1e-4 * np.eye(dim)
    s_chol = np.linalg.cholesky(cov)
    s_inv = np.linalg.inv(s_chol)
    log_det_s = float(np.sum(np.log(np.diag(s_chol))))
    z_train = diff @ s_inv.T

    # 2. Fit strictly convex surrogate energy E_tilde(z) by maximizing exact log q_phi(z)
    n_units = 24
    df_eta = 10.0
    model = _ConvexEnergy(dim=dim, n_units=n_units, df_eta=df_eta, eps_a=0.05)
    theta0 = model.init_params(rng)

    res = minimize(
        model.neg_log_lik_and_grad,
        theta0,
        args=(z_train, w_train, 2e-4),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 110, "ftol": 1e-7},
    )
    theta_hat = res.x

    # 3. Sample eta ~ Student-t(0, I_d, df_eta) and solve z*(eta) = argmin [E_tilde(z) - eta^T z]
    eta = _sample_student_t(rng, n_samples, dim, df_eta)
    z_star, eta_exact, hess_star = model.solve_perturb_map(theta_hat, eta)

    # 4. Exact normalized log_q via implicit differentiation:
    #    log q(x*) = log p_eta(grad E_tilde(z*)) + log |det H_{E_tilde}(z*)| - log |det S|
    _, logdet_h = np.linalg.slogdet(hess_star)
    log_q = _student_t_logpdf(eta_exact, df_eta) + logdet_h - log_det_s
    samples = mu[None, :] + z_star @ s_chol.T
    return samples, log_q
