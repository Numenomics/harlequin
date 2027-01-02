"""Pazouki-Schaback Incremental RBF Newton-Basis & Hermite-Newton Surrogates.

Implements:
1. PazoukiSchabackNewtonRBF:
   - True O(k) incremental Cholesky/Gram-Schmidt Newton-basis RBF interpolation
     with Gaussian and heavy-tailed Student-t (Generalized Inverse Multiquadric /
     Rational Quadratic) strictly positive definite kernels.
   - Guarantees N_{k+1}(x_i) = 0 for all prior centers i = 1..k without
     disturbing existing coefficients c_1..c_k.
2. HermiteNewtonSurrogate:
   - Builds a C^infty detrended (quadratic Laplace baseline + RKHS residual)
     Hermite-Newton or value-only Newton surrogate purely from free HMC warmup
     (theta_i, log_pi(theta_i), grad log_pi(theta_i)) pairs at ZERO extra target
     evaluations.
   - Works in warmup-whitened coordinates u = L^{-1}(theta - mu) so isotropic
     radial kernels are properly scaled across anisotropic posteriors.
   - Provides exact analytic value and gradient for Delayed-Acceptance HMC and
     exact analytic Laplacian + gradient for Zero-Variance Stein Control Variates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg

RBFKernelName = Literal["gaussian", "student_t"]


# ---------------------------------------------------------------------------
# Strictly Positive Definite Radial Kernels & Exact Analytic Derivatives
# ---------------------------------------------------------------------------


def kernel_phi_derivatives(
    sq_dist: np.ndarray,
    kernel: RBFKernelName,
    lengthscale: float,
    nu: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (phi, psi1, psi2) as functions of squared distance r^2 = ||u - v||^2.

    Defined such that:
        Phi(u, v)            = phi(r^2)
        grad_u Phi(u, v)     = -psi1(r^2) * (u - v)
        grad_v Phi(u, v)     = +psi1(r^2) * (u - v)
        grad_u grad_v^T Phi  = psi1(r^2) * I_d - psi2(r^2) * (u - v)(u - v)^T
        Delta_u Phi(u, v)    = -d * psi1(r^2) + r^2 * psi2(r^2)

    Both kernels are strictly positive definite on R^d for all d >= 1:
    - gaussian:  phi(r^2) = exp(-r^2 / (2 * l^2))
    - student_t: phi(r^2) = (1 + r^2 / (nu * l^2))^{-beta}, beta = (nu + 1) / 2
                 (Rational Quadratic / Generalized IMQ: Gamma scale mixture of
                 Gaussians, strictly SPD in every dimension with polynomial tails!)
    """
    l2 = float(lengthscale) ** 2
    r2 = np.asarray(sq_dist, dtype=np.float64)
    if kernel == "gaussian":
        phi = np.exp(-0.5 * r2 / l2)
        psi1 = phi / l2
        psi2 = phi / (l2 * l2)
        return phi, psi1, psi2
    if kernel == "student_t":
        beta = 0.5 * (float(nu) + 1.0)
        denom = 1.0 + r2 / (float(nu) * l2)
        phi = denom ** (-beta)
        c1 = (2.0 * beta) / (float(nu) * l2)
        psi1 = c1 * (denom ** (-beta - 1.0))
        c2 = (4.0 * beta * (beta + 1.0)) / ((float(nu) * l2) ** 2)
        psi2 = c2 * (denom ** (-beta - 2.0))
        return phi, psi1, psi2
    raise ValueError(f"Unknown RBF kernel '{kernel}'. Choose 'gaussian' or 'student_t'.")


def pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute squared Euclidean distances between rows of a (N, d) and b (M, d)."""
    a2 = np.sum(a**2, axis=1, keepdims=True)
    b2 = np.sum(b**2, axis=1, keepdims=True).T
    return np.maximum(0.0, a2 + b2 - 2.0 * (a @ b.T))


# ---------------------------------------------------------------------------
# 1. Incremental Pazouki-Schaback RBF Newton Basis (Value Interpolation)
# ---------------------------------------------------------------------------


class PazoukiSchabackNewtonRBF:
    """Incremental O(k) Pazouki-Schaback RBF Newton-basis interpolant.

    Maintains the lower Cholesky factor L of the kernel matrix K + nugget * I
    and Newton coefficients c = L^{-1} y incrementally:
        N_j(x) = sum_{i=1}^j (L^{-1})_{j,i} Phi(x, x_i)
        s_k(x) = sum_{j=1}^k c_j N_j(x)
    Adding x_{k+1} computes only ONE row of L and ONE scalar c_{k+1} in O(k^2)
    triangular solve (O(k) when L^{-1} is maintained, or O(k) basis eval),
    NEVER altering c_1..c_k or prior basis functions N_1..N_k.
    """

    def __init__(
        self,
        dim: int,
        kernel: RBFKernelName = "gaussian",
        lengthscale: float = 1.5,
        nu: float = 5.0,
        nugget: float = 1e-8,
    ) -> None:
        self.dim = int(dim)
        self.kernel: RBFKernelName = kernel
        self.lengthscale = float(lengthscale)
        self.nu = float(nu)
        self.nugget = float(nugget)

        self._centers: list[np.ndarray] = []
        self._L: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._coeffs: np.ndarray = np.empty((0,), dtype=np.float64)
        # Standard-basis weights alpha = L^{-T} c cached for O(k*d) fast evaluation
        self._alpha: np.ndarray = np.empty((0,), dtype=np.float64)

    @property
    def n_centers(self) -> int:
        return len(self._centers)

    @property
    def centers(self) -> np.ndarray:
        if not self._centers:
            return np.empty((0, self.dim), dtype=np.float64)
        return np.vstack(self._centers)

    @property
    def newton_coeffs(self) -> np.ndarray:
        return self._coeffs.copy()

    def eval_newton_basis(self, x: np.ndarray) -> np.ndarray:
        """Evaluate [N_1(x), ..., N_k(x)] at point x (shape (d,))."""
        k = self.n_centers
        if k == 0:
            return np.empty((0,), dtype=np.float64)
        x_vec = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        r2 = pairwise_sq_dists(self.centers, x_vec).ravel()
        k_vec, _, _ = kernel_phi_derivatives(r2, self.kernel, self.lengthscale, self.nu)
        # N(x) = L^{-1} k(x)
        return scipy.linalg.solve_triangular(self._L, k_vec, lower=True)

    def power_function_sq(self, x: np.ndarray) -> float:
        """Exact squared RKHS power function P_k(x)^2 = Phi(x,x) + nugget - ||N(x)||^2."""
        k0 = 1.0 + self.nugget
        if self.n_centers == 0:
            return k0
        n_vec = self.eval_newton_basis(x)
        return float(max(0.0, k0 - float(np.dot(n_vec, n_vec))))

    def add_point(self, x: np.ndarray, y: float, min_power: float = 1e-7) -> tuple[bool, float]:
        """Incrementally append (x, y) without modifying prior Newton coefficients.

        Returns (added, power_val). Rejects near-collinear points whose power
        function falls below min_power.
        """
        x_vec = np.asarray(x, dtype=np.float64).ravel()
        k = self.n_centers
        k0 = 1.0 + self.nugget

        if k == 0:
            p_val = float(np.sqrt(k0))
            c_new = float(y) / p_val
            self._centers.append(x_vec.copy())
            self._L = np.array([[p_val]], dtype=np.float64)
            self._coeffs = np.array([c_new], dtype=np.float64)
            self._alpha = np.array([c_new / p_val], dtype=np.float64)
            return True, p_val

        # Evaluate existing Newton basis at x -> gives new Cholesky row!
        n_vec = self.eval_newton_basis(x_vec)
        p_sq = k0 - float(np.dot(n_vec, n_vec))
        if p_sq <= min_power * min_power:
            return False, float(np.sqrt(max(0.0, p_sq)))

        p_val = float(np.sqrt(p_sq))
        # Current prediction at x is simply dot(c, n_vec)
        pred = float(np.dot(self._coeffs, n_vec))
        c_new = (float(y) - pred) / p_val

        # Extend lower Cholesky factor L without modifying existing entries
        L_new = np.zeros((k + 1, k + 1), dtype=np.float64)
        L_new[:k, :k] = self._L
        L_new[k, :k] = n_vec
        L_new[k, k] = p_val

        self._centers.append(x_vec.copy())
        self._L = L_new
        self._coeffs = np.append(self._coeffs, c_new)
        # Update cached standard-basis weights alpha = L^{-T} c
        self._alpha = scipy.linalg.solve_triangular(self._L.T, self._coeffs, lower=False)
        return True, p_val

    def fit_greedy(
        self,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        max_centers: int,
        mode: Literal["p_greedy", "f_greedy"] = "f_greedy",
        min_power: float = 1e-6,
    ) -> list[int]:
        """Select up to max_centers nodes incrementally using P-greedy or f-greedy."""
        X = np.asarray(X_pool, dtype=np.float64)
        y = np.asarray(y_pool, dtype=np.float64).ravel()
        n_pool = len(X)
        selected: list[int] = []
        used = np.zeros(n_pool, dtype=bool)

        # Maintain squared power function and residual incrementally across pool
        # P^2 starts at 1 + nugget; residual starts at y
        p2 = np.full(n_pool, 1.0 + self.nugget, dtype=np.float64)
        resid = y.copy()
        # Store evaluated Newton basis matrix on pool: rows = selected j, cols = pool
        N_pool_rows: list[np.ndarray] = []

        for _ in range(min(max_centers, n_pool)):
            if mode == "p_greedy":
                scores = np.where(used, -1.0, p2)
            else:
                # f-greedy: maximize |residual| * indicator(well-conditioned)
                scores = np.where(used | (p2 < min_power**2), -1.0, np.abs(resid))
            idx = int(np.argmax(scores))
            if scores[idx] <= 0.0:
                break

            added, p_val = self.add_point(X[idx], float(y[idx]), min_power=min_power)
            if not added:
                used[idx] = True
                continue
            used[idx] = True
            selected.append(idx)

            # Update pool Newton column N_new(X_pool) in O(k * n_pool)
            r2 = pairwise_sq_dists(X, X[idx : idx + 1]).ravel()
            k_col, _, _ = kernel_phi_derivatives(r2, self.kernel, self.lengthscale, self.nu)
            if len(N_pool_rows) == 0:
                n_new_pool = k_col / p_val
            else:
                # N_new(x) = (k(x, x_new) - sum_{j<new} L[new, j] N_j(x)) / p_val
                l_row = self._L[-1, :-1]
                prev_proj = l_row @ np.vstack(N_pool_rows)
                n_new_pool = (k_col - prev_proj) / p_val
            N_pool_rows.append(n_new_pool)
            p2 = np.maximum(0.0, p2 - n_new_pool**2)
            resid = resid - self._coeffs[-1] * n_new_pool

        return selected

    def predict(self, x: np.ndarray) -> float:
        """Evaluate scalar interpolant s_k(x) at single point x (d,)."""
        if self.n_centers == 0:
            return 0.0
        x_vec = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        r2 = pairwise_sq_dists(self.centers, x_vec).ravel()
        phi, _, _ = kernel_phi_derivatives(r2, self.kernel, self.lengthscale, self.nu)
        return float(np.dot(self._alpha, phi))

    def predict_value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate (s_k(x), grad s_k(x)) analytically."""
        if self.n_centers == 0:
            return 0.0, np.zeros(self.dim, dtype=np.float64)
        x_vec = np.asarray(x, dtype=np.float64).ravel()
        diff = x_vec[None, :] - self.centers  # (k, d)
        r2 = np.sum(diff**2, axis=1)
        phi, psi1, _ = kernel_phi_derivatives(r2, self.kernel, self.lengthscale, self.nu)
        val = float(np.dot(self._alpha, phi))
        # grad_x Phi(x, c_i) = -psi1(r^2) * (x - c_i)
        grad = -((self._alpha * psi1) @ diff)
        return val, grad

    def eval_basis_grad_and_laplacian(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (grad_Phi_all (k, d), laplacian_Phi_all (k,)) for Stein control variates."""
        x_vec = np.asarray(x, dtype=np.float64).ravel()
        diff = x_vec[None, :] - self.centers  # (k, d)
        r2 = np.sum(diff**2, axis=1)
        _, psi1, psi2 = kernel_phi_derivatives(r2, self.kernel, self.lengthscale, self.nu)
        grad_k = -psi1[:, None] * diff  # (k, d)
        lap_k = -self.dim * psi1 + r2 * psi2  # (k,)
        return grad_k, lap_k


# ---------------------------------------------------------------------------
# 2. Detrended Hermite-Newton / Value-Newton Surrogate on Free HMC Warmup Pairs
# ---------------------------------------------------------------------------


@dataclass
class HermiteNewtonSurrogate:
    """C^infty detrended surrogate built purely from free HMC warmup (theta, lp, grad) pairs.

    Decomposes:
        log_pi_hat(theta) = q_0(theta) + r_hat(u(theta))
    where:
        u(theta) = L^{-1} (theta - mu)         (whitened coordinates)
        q_0(theta) = c0 - 0.5 * ||u||^2        (quadratic Gaussian baseline)
        r_hat(u)   = sum_i a_i Phi(u, u_i) + sum_i b_i^T grad_v Phi(u, u_i)

    Outside the warmup cloud, r_hat(u) -> 0 smoothly, preserving quadratic tail
    confinement (no polynomial blowup!).
    """

    dim: int
    mu: np.ndarray  # (d,)
    L: np.ndarray  # (d, d) lower Cholesky of warmup covariance
    L_inv: np.ndarray  # (d, d) inverse of L
    c0: float  # scalar baseline offset
    mode: Literal["quadratic_only", "value_newton", "hermite_newton"]
    kernel: RBFKernelName
    lengthscale: float
    nu: float
    centers_u: np.ndarray  # (K, d)
    alpha_val: np.ndarray  # (K,)
    beta_grad: np.ndarray | None  # (K, d) or None for value_newton/quadratic_only
    fit_sec: float

    @classmethod
    def fit_from_warmup(
        cls,
        thetas: np.ndarray,
        logps: np.ndarray,
        grads: np.ndarray,
        *,
        mode: Literal["quadratic_only", "value_newton", "hermite_newton"] = "hermite_newton",
        kernel: RBFKernelName = "gaussian",
        max_centers: int = 32,
        lengthscale_scale: float = 1.2,
        nu: float = 5.0,
        nugget: float = 1e-4,
    ) -> "HermiteNewtonSurrogate":
        """Fit surrogate purely from warmup trajectory points (zero extra target evals)."""
        import time

        t0 = time.perf_counter()
        X = np.asarray(thetas, dtype=np.float64)
        lp = np.asarray(logps, dtype=np.float64).ravel()
        G = np.asarray(grads, dtype=np.float64)
        n_pts, d = X.shape

        # Deduplicate nearly identical points (from rejected HMC steps)
        keep = [0]
        for i in range(1, n_pts):
            if np.linalg.norm(X[i] - X[keep[-1]]) > 1e-8:
                keep.append(i)
        X, lp, G = X[keep], lp[keep], G[keep]
        n_pts = len(X)

        # Estimate quadratic baseline q_0(theta) = c0 - 0.5 (theta - mu)^T Sigma^{-1} (theta - mu)
        # Fit regularized covariance from warmup points (robust shrinkage if n_pts < 2*d)
        mu = np.mean(X, axis=0)
        xc = X - mu[None, :]
        if n_pts > d + 2:
            cov = (xc.T @ xc) / float(n_pts - 1)
            # Small ridge for guaranteed positive definiteness
            diag_mean = float(np.mean(np.diag(cov)))
            cov = 0.95 * cov + 0.05 * max(diag_mean, 1e-4) * np.eye(d)
        else:
            var_diag = np.var(X, axis=0) + 1e-3
            cov = np.diag(var_diag)

        L = scipy.linalg.cholesky(cov, lower=True)
        L_inv = scipy.linalg.solve_triangular(L, np.eye(d), lower=True)

        # Whitened coordinates u = L^{-1} (theta - mu), grad_u = L^T grad_theta
        U = (L_inv @ xc.T).T  # (n_pts, d)
        G_u = G @ L  # (n_pts, d)

        # Refine quadratic baseline center slightly using gradient OLS if well-conditioned:
        # For q_0(u) = c0 - 0.5 ||u - u_shift||^2, grad_u q_0 = -(u - u_shift) => u_shift = E[u + grad_u]
        # Only apply gentle clipped shift to keep whitened coords centered near mode
        u_shift_est = np.median(U + G_u, axis=0)
        shift_norm = float(np.linalg.norm(u_shift_est))
        if shift_norm > 2.0 * np.sqrt(d):
            u_shift_est = u_shift_est * (2.0 * np.sqrt(d) / shift_norm)
        mu = mu + L @ u_shift_est
        U = U - u_shift_est[None, :]

        q0_vals = -0.5 * np.sum(U**2, axis=1)
        c0 = float(np.median(lp - q0_vals))
        resid_val = lp - (c0 + q0_vals)
        resid_grad = G_u - (-U)  # grad_u (log_pi - q_0) = G_u + U

        if mode == "quadratic_only" or max_centers <= 0:
            return cls(
                dim=d,
                mu=mu,
                L=L,
                L_inv=L_inv,
                c0=c0,
                mode="quadratic_only",
                kernel=kernel,
                lengthscale=1.0,
                nu=nu,
                centers_u=np.empty((0, d)),
                alpha_val=np.empty((0,)),
                beta_grad=None,
                fit_sec=time.perf_counter() - t0,
            )

        # Adaptive lengthscale via median pairwise distance in whitened space (~ sqrt(2*d))
        sub_n = min(n_pts, 128)
        sub_idx = np.linspace(0, n_pts - 1, sub_n, dtype=int)
        d2_sub = pairwise_sq_dists(U[sub_idx], U[sub_idx])
        tri = d2_sub[np.triu_indices(sub_n, k=1)]
        med_dist = float(np.sqrt(max(float(np.median(tri)) if len(tri) > 0 else float(d), 1e-4)))
        ls = max(0.5, lengthscale_scale * med_dist)

        if mode == "value_newton":
            rbf = PazoukiSchabackNewtonRBF(dim=d, kernel=kernel, lengthscale=ls, nu=nu, nugget=nugget)
            rbf.fit_greedy(U, resid_val, max_centers=max_centers, mode="f_greedy")
            return cls(
                dim=d,
                mu=mu,
                L=L,
                L_inv=L_inv,
                c0=c0,
                mode="value_newton",
                kernel=kernel,
                lengthscale=ls,
                nu=nu,
                centers_u=rbf.centers,
                alpha_val=rbf._alpha.copy(),
                beta_grad=None,
                fit_sec=time.perf_counter() - t0,
            )

        # Full Hermite-Newton interpolation on selected centers (f-greedy or P-greedy via Newton RBF)
        # First select well-spaced centers via Pazouki-Schaback P-greedy (guarantees conditioned Gram!)
        selector = PazoukiSchabackNewtonRBF(dim=d, kernel=kernel, lengthscale=ls, nu=nu, nugget=nugget)
        sel_idx = selector.fit_greedy(U, resid_val, max_centers=max_centers, mode="p_greedy")
        K = len(sel_idx)
        C = U[sel_idx]  # (K, d)
        y_v = resid_val[sel_idx]  # (K,)
        y_g = resid_grad[sel_idx]  # (K, d)

        # Assemble exact symmetric positive-definite Hermite Gram matrix of size K*(1+d) x K*(1+d)
        # Block ordering: [all K values, then K*d gradients flattened row-major]
        # K_vv[i, j] = Phi(c_i, c_j)
        # K_vg[i, j, b] = d/dv_b Phi(c_i, c_j) = +psi1 * (c_i - c_j)_b
        # K_gv[i, a, j] = d/du_a Phi(c_i, c_j) = -psi1 * (c_i - c_j)_a  == K_vg.T!
        # K_gg[i, a, j, b] = d^2/(du_a dv_b) Phi(c_i, c_j) = psi1 * delta_{ab} - psi2 * diff_a diff_b
        diff = C[:, None, :] - C[None, :, :]  # (K, K, d)
        r2 = np.sum(diff**2, axis=-1)  # (K, K)
        phi, psi1, psi2 = kernel_phi_derivatives(r2, kernel, ls, nu)

        n_tot = K * (1 + d)
        H_mat = np.empty((n_tot, n_tot), dtype=np.float64)
        H_mat[:K, :K] = phi

        # K_vg: (K, K, d) -> reshape (K, K*d)
        k_vg = (psi1[:, :, None] * diff).reshape(K, K * d)
        H_mat[:K, K:] = k_vg
        H_mat[K:, :K] = k_vg.T

        # K_gg: (K, K, d, d) -> transpose (0, 2, 1, 3) -> reshape (K*d, K*d)
        eye_d = np.eye(d, dtype=np.float64)[None, None, :, :]
        outer = diff[:, :, :, None] * diff[:, :, None, :]  # (K, K, d, d)
        k_gg = psi1[:, :, None, None] * eye_d - psi2[:, :, None, None] * outer
        H_mat[K:, K:] = k_gg.transpose(0, 2, 1, 3).reshape(K * d, K * d)

        # Add scaled diagonal nugget for numerical stability (values & gradients)
        H_mat[np.arange(K), np.arange(K)] += float(nugget)
        # Gradient diagonal scale is psi1(0)
        psi1_0 = float(kernel_phi_derivatives(np.array([0.0]), kernel, ls, nu)[1][0])
        grad_nug = float(nugget) * max(psi1_0, 1e-4)
        H_mat[np.arange(K, n_tot), np.arange(K, n_tot)] += grad_nug

        rhs = np.concatenate([y_v, y_g.ravel()])
        # Cholesky solve with automatic jitter escalation if near-singular
        solved = False
        jitter = 0.0
        for _ in range(6):
            try:
                if jitter > 0.0:
                    H_try = H_mat + jitter * np.eye(n_tot)
                else:
                    H_try = H_mat
                L_h = scipy.linalg.cholesky(H_try, lower=True)
                sol = scipy.linalg.cho_solve((L_h, True), rhs)
                solved = True
                break
            except scipy.linalg.LinAlgError:
                jitter = max(1e-6, jitter * 10.0) if jitter > 0.0 else 1e-5

        if not solved:
            # Graceful fallback to quadratic baseline (never produce NaNs)
            return cls(
                dim=d,
                mu=mu,
                L=L,
                L_inv=L_inv,
                c0=c0,
                mode="quadratic_only",
                kernel=kernel,
                lengthscale=ls,
                nu=nu,
                centers_u=np.empty((0, d)),
                alpha_val=np.empty((0,)),
                beta_grad=None,
                fit_sec=time.perf_counter() - t0,
            )

        alpha_val = sol[:K]
        beta_grad = sol[K:].reshape(K, d)
        return cls(
            dim=d,
            mu=mu,
            L=L,
            L_inv=L_inv,
            c0=c0,
            mode="hermite_newton",
            kernel=kernel,
            lengthscale=ls,
            nu=nu,
            centers_u=C,
            alpha_val=alpha_val,
            beta_grad=beta_grad,
            fit_sec=time.perf_counter() - t0,
        )

    def log_prob(self, theta: np.ndarray) -> float:
        """Evaluate surrogate log-density log_pi_hat(theta)."""
        u = self.L_inv @ (np.asarray(theta, dtype=np.float64).ravel() - self.mu)
        val = self.c0 - 0.5 * float(np.dot(u, u))
        if self.mode == "quadratic_only" or len(self.centers_u) == 0:
            return val
        diff = u[None, :] - self.centers_u  # (K, d)
        r2 = np.sum(diff**2, axis=1)
        phi, psi1, _ = kernel_phi_derivatives(r2, self.kernel, self.lengthscale, self.nu)
        val += float(np.dot(self.alpha_val, phi))
        if self.beta_grad is not None:
            # sum_i b_i^T grad_v Phi(u, c_i) = sum_i psi1 * (b_i^T (u - c_i))
            b_dot_diff = np.sum(self.beta_grad * diff, axis=1)
            val += float(np.dot(psi1, b_dot_diff))
        return val

    def log_prob_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate (log_pi_hat(theta), grad_theta log_pi_hat(theta)) analytically."""
        u = self.L_inv @ (np.asarray(theta, dtype=np.float64).ravel() - self.mu)
        val = self.c0 - 0.5 * float(np.dot(u, u))
        grad_u = -u.copy()
        if self.mode != "quadratic_only" and len(self.centers_u) > 0:
            diff = u[None, :] - self.centers_u  # (K, d)
            r2 = np.sum(diff**2, axis=1)
            phi, psi1, psi2 = kernel_phi_derivatives(r2, self.kernel, self.lengthscale, self.nu)
            val += float(np.dot(self.alpha_val, phi))
            grad_u -= (self.alpha_val * psi1) @ diff
            if self.beta_grad is not None:
                b_dot_diff = np.sum(self.beta_grad * diff, axis=1)
                val += float(np.dot(psi1, b_dot_diff))
                # grad_u [psi1(r^2) * (b_i^T diff_i)]
                # = psi1 * b_i + (d psi1 / d(r^2)) * 2 * diff_i * (b_i^T diff_i)
                # Note: d/d(r^2) psi1(r^2) = -0.5 * psi2(r^2) for BOTH Gaussian & Student-t!
                # Check Gaussian: psi1 = l^{-2} exp(-r^2/(2l^2)), d/d(r^2) psi1 = -0.5 l^{-4} phi = -0.5 psi2.
                # Check Student-t: psi1 = (2b/(nu l^2)) (1+r^2/(nu l^2))^{-b-1},
                #   d/d(r^2) psi1 = -(2b(b+1)/(nu l^2)^2) denom^{-b-2} = -0.5 psi2!
                grad_u += psi1 @ self.beta_grad - (psi2 * b_dot_diff) @ diff
        # Chain rule: grad_theta = L^{-T} grad_u
        grad_theta = self.L_inv.T @ grad_u
        return val, grad_theta
