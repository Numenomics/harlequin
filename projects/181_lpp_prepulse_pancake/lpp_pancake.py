"""LPP Tin-Droplet Pre-Pulse + Main-Pulse Two-Stage Diffeomorphic Pancaking.

Exactness tier: T2 (strictly exact once Stage-1 pancake diffeomorphism T_psi is frozen).

Wild DNA gene:
    EUV 13.5 nm light sources fire a dual-pulse laser sequence at falling molten tin droplets:
      - Stage 1 (Pre-Pulse): a low-energy pre-pulse flattens the dense spherical droplet
        (which would reflect or shadow the main beam) into a thin, optically uniform pancake.
      - Stage 2 (Main-Pulse): a high-energy CO2 laser vaporizes the frozen pancake cleanly
        with maximal conversion efficiency.
    In Bayesian sampling, Stage 1 fits a minimal, globally invertible radial + hierarchical
    scale pancake diffeomorphism T_psi from a cheap pilot and FREEZES psi. Stage 2 runs
    exact HMC (or IMH) on the smooth, flattened pullback target
        log pi_tilde(z) = log pi(T_psi(z)) + log |det DT_psi(z)|
    and pushes every sample back via x = T_psi(z).

Mathematical summary:
    T_psi = T_scale o T_radial:
      1. Radial Tail-Pancake (flattens heavy Student-t / Cauchy tails into log-concave exp tails):
             u = T_radial(z) = [sinh(alpha * r) / (alpha * r)] * z,    r = ||z||_2
             T_radial^{-1}(u) = [arcsinh(alpha * R) / (alpha * R)] * u, R = ||u||_2
             log |det DT_radial(z)| = log cosh(alpha * r) + (d - 1) * log(sinh(alpha * r) / (alpha * r)).
      2. Hierarchical Scale-Sheet (flattens Neal's Funnel throat into an isotropic sheet):
             x_{i*} = m + s_0 * u_{i*}
             x_{-i*} = mu_{-i*} + exp(phi(beta * u_{i*})) * (L_sub @ u_{-i*}),  phi(w) = c * tanh(w / c)
             log |det DT_scale(u)| = log s_0 + sum log diag(L_sub) + sum_j phi(beta_j * u_{i*}).
    Both layers are C^infty globally bijective with exact closed-form inverse, Jacobian
    determinant, and analytic VJP gradients for HMC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import linalg, optimize, special


# ---------------------------------------------------------------------------
# Targets with exact analytic log_prob & gradients (2D/10D Funnel, Student-t, Banana)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiffTarget:
    name: str
    dim: int
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    exact_sample: Callable[[int, np.random.Generator], np.ndarray]
    true_mean: np.ndarray
    true_var: np.ndarray


def make_neals_funnel(dim: int = 10, sigma_v: float = 3.0) -> DiffTarget:
    """Neal's Funnel in R^dim: v ~ N(0, sigma_v^2), x_j | v ~ N(0, exp(v))."""
    log_2pi = float(np.log(2.0 * np.pi))
    log_sv = float(np.log(sigma_v))
    inv_sv2 = 1.0 / (sigma_v**2)

    def log_prob_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        theta = np.asarray(theta, dtype=np.float64)
        v = float(theta[0])
        x = theta[1:]
        ev_inv = float(np.exp(-np.clip(v, -60.0, 60.0)))
        sum_x2 = float(np.dot(x, x))
        lp = (
            -0.5 * (v**2) * inv_sv2
            - log_sv
            - 0.5 * dim * log_2pi
            - 0.5 * (dim - 1) * v
            - 0.5 * sum_x2 * ev_inv
        )
        grad = np.empty_like(theta)
        grad[0] = -v * inv_sv2 - 0.5 * (dim - 1) + 0.5 * sum_x2 * ev_inv
        grad[1:] = -x * ev_inv
        return float(lp), grad

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        v = rng.normal(0.0, sigma_v, size=(n, 1))
        x = np.exp(0.5 * v) * rng.standard_normal(size=(n, dim - 1))
        return np.hstack([v, x])

    true_var = np.empty(dim, dtype=np.float64)
    true_var[0] = sigma_v**2
    true_var[1:] = np.exp(0.5 * sigma_v**2)
    return DiffTarget(
        name=f"neals_funnel_{dim}d",
        dim=dim,
        log_prob_and_grad=log_prob_and_grad,
        exact_sample=exact_sample,
        true_mean=np.zeros(dim),
        true_var=true_var,
    )


def make_student_t(dim: int = 10, nu: float = 2.5, rho: float = 0.5) -> DiffTarget:
    """Heavy-tailed correlated multivariate Student-t target (matches harlequin/shared/targets.py)."""
    idx = np.arange(dim)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    chol = linalg.cholesky(cov, lower=True)
    inv_cov = linalg.cho_solve((chol, True), np.eye(dim))
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    log_norm = (
        float(special.gammaln(0.5 * (nu + dim)))
        - float(special.gammaln(0.5 * nu))
        - 0.5 * dim * np.log(nu * np.pi)
        - 0.5 * logdet
    )

    def log_prob_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        theta = np.asarray(theta, dtype=np.float64)
        inv_theta = inv_cov @ theta
        quad = float(np.dot(theta, inv_theta))
        denom = nu + quad
        lp = log_norm - 0.5 * (nu + dim) * np.log1p(quad / nu)
        grad = -((nu + dim) / denom) * inv_theta
        return float(lp), grad

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal(size=(n, dim)) @ chol.T
        chi2 = rng.chisquare(nu, size=(n, 1))
        return z / np.sqrt(chi2 / nu)

    true_var = np.full(dim, np.inf) if nu <= 2.0 else (nu / (nu - 2.0)) * np.diag(cov)
    return DiffTarget(
        name=f"student_t_{dim}d_nu{nu}",
        dim=dim,
        log_prob_and_grad=log_prob_and_grad,
        exact_sample=exact_sample,
        true_mean=np.zeros(dim),
        true_var=true_var,
    )


def make_banana_2d(b: float = 0.25, sigma_x: float = 2.0, sigma_y: float = 0.35) -> DiffTarget:
    log_norm = -float(np.log(2.0 * np.pi * sigma_x * sigma_y))
    inv_sx2 = 1.0 / (sigma_x**2)
    inv_sy2 = 1.0 / (sigma_y**2)

    def log_prob_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        x1, x2 = float(theta[0]), float(theta[1])
        r = x2 - b * (x1**2 - sigma_x**2)
        lp = log_norm - 0.5 * (x1**2) * inv_sx2 - 0.5 * (r**2) * inv_sy2
        g1 = -x1 * inv_sx2 + (2.0 * b * x1) * r * inv_sy2
        g2 = -r * inv_sy2
        return lp, np.array([g1, g2], dtype=np.float64)

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        x1 = rng.normal(0.0, sigma_x, size=n)
        x2 = b * (x1**2 - sigma_x**2) + rng.normal(0.0, sigma_y, size=n)
        return np.column_stack([x1, x2])

    return DiffTarget(
        name="banana_2d",
        dim=2,
        log_prob_and_grad=log_prob_and_grad,
        exact_sample=exact_sample,
        true_mean=np.zeros(2),
        true_var=np.array([sigma_x**2, 2.0 * (b**2) * (sigma_x**4) + sigma_y**2]),
    )


# ---------------------------------------------------------------------------
# Pancake Diffeomorphism T_psi = T_scale o T_radial (Exact Inverse, LogDet, VJP)
# ---------------------------------------------------------------------------


def _sinh_over_x(ar: float) -> float:
    """Stable C^infty evaluation of sinh(x) / x."""
    if abs(ar) < 1e-4:
        a2 = ar * ar
        return 1.0 + a2 / 6.0 + (a2 * a2) / 120.0
    return float(np.sinh(ar) / ar)


def _cosh_minus_sinhx_over_x2(ar: float) -> float:
    """Stable C^infty evaluation of (cosh(x) - sinh(x)/x) / x^2."""
    if abs(ar) < 1e-3:
        a2 = ar * ar
        return (1.0 / 3.0) + a2 / 30.0 + (a2 * a2) / 840.0
    return float((np.cosh(ar) - np.sinh(ar) / ar) / (ar * ar))


def _tanh_over_x(ar: float) -> float:
    if abs(ar) < 1e-4:
        a2 = ar * ar
        return 1.0 - a2 / 3.0 + (2.0 / 15.0) * (a2 * a2)
    return float(np.tanh(ar) / ar)


@dataclass(frozen=True)
class PancakeDiffeomorphism:
    """Frozen invertible two-layer pancake diffeomorphism T_psi = T_scale o T_radial."""

    dim: int
    driver_idx: int
    driver_mean: float
    driver_scale: float
    fiber_mean: np.ndarray  # (d - 1,)
    fiber_chol: np.ndarray  # (d - 1, d - 1) lower triangular with positive diagonal
    scale_beta: np.ndarray  # (d - 1,) coupling from u[driver_idx] to log scale of fiber
    radial_alpha: float = 0.0  # >= 0 radial sinh tail-pancake parameter
    soft_clip: float = 12.0  # smooth tanh bound on log-scale exponent

    def __post_init__(self) -> None:
        fiber_idx = np.array([j for j in range(self.dim) if j != self.driver_idx], dtype=np.int64)
        logdet_L = float(np.sum(np.log(np.diag(self.fiber_chol))))
        object.__setattr__(self, "_fiber_idx", fiber_idx)
        object.__setattr__(self, "_logdet_scale_const", float(np.log(self.driver_scale)) + logdet_L)

    # --- Layer 1: Radial Tail-Pancake T_radial(z) -> u ---

    def _radial_forward(self, z: np.ndarray) -> tuple[np.ndarray, float]:
        alpha = self.radial_alpha
        if alpha <= 0.0:
            return z.copy(), 0.0
        r = float(np.linalg.norm(z))
        ar = alpha * r
        s = _sinh_over_x(ar)
        u = s * z
        logdet = float(np.log(np.cosh(ar))) + (self.dim - 1) * float(np.log(s))
        return u, logdet

    def _radial_inverse(self, u: np.ndarray) -> np.ndarray:
        alpha = self.radial_alpha
        if alpha <= 0.0:
            return u.copy()
        R = float(np.linalg.norm(u))
        if R == 0.0:
            return np.zeros_like(u)
        r = float(np.arcsinh(alpha * R) / alpha)
        return (r / R) * u

    def _radial_vjp_and_logdet_grad(self, z: np.ndarray, g_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (DT_radial(z)^T g_u, grad_z log|det DT_radial(z)|)."""
        alpha = self.radial_alpha
        if alpha <= 0.0:
            return g_u.copy(), np.zeros_like(z)
        r = float(np.linalg.norm(z))
        ar = alpha * r
        s = _sinh_over_x(ar)
        # (cosh(ar) - s) / r^2 = alpha^2 * (cosh(ar) - sinh(ar)/ar) / (ar)^2
        c2 = (alpha**2) * _cosh_minus_sinhx_over_x2(ar)
        g_z = s * g_u + c2 * float(np.dot(z, g_u)) * z
        # grad_z log|det DT_radial(z)| = [alpha^2 * tanh(ar)/ar + (d-1) * c2 / s] * z
        ld_coeff = (alpha**2) * _tanh_over_x(ar) + (self.dim - 1) * (c2 / s)
        grad_ld = ld_coeff * z
        return g_z, grad_ld

    # --- Layer 2: Hierarchical Scale-Sheet T_scale(u) -> x ---

    def _phi_and_deriv(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.soft_clip
        th = np.tanh(w / c)
        return c * th, 1.0 - th * th

    def _scale_forward(self, u: np.ndarray) -> tuple[np.ndarray, float]:
        x = np.empty(self.dim, dtype=np.float64)
        u_drv = float(u[self.driver_idx])
        u_fib = u[self._fiber_idx]
        x[self.driver_idx] = self.driver_mean + self.driver_scale * u_drv
        phi_v, _ = self._phi_and_deriv(self.scale_beta * u_drv)
        a = np.exp(phi_v)
        y_fib = self.fiber_chol @ u_fib
        x[self._fiber_idx] = self.fiber_mean + a * y_fib
        logdet = self._logdet_scale_const + float(np.sum(phi_v))
        return x, logdet

    def _scale_inverse(self, x: np.ndarray) -> np.ndarray:
        u = np.empty(self.dim, dtype=np.float64)
        u_drv = (float(x[self.driver_idx]) - self.driver_mean) / self.driver_scale
        u[self.driver_idx] = u_drv
        phi_v, _ = self._phi_and_deriv(self.scale_beta * u_drv)
        a = np.exp(phi_v)
        scaled_rhs = (x[self._fiber_idx] - self.fiber_mean) / a
        u[self._fiber_idx] = linalg.solve_triangular(self.fiber_chol, scaled_rhs, lower=True)
        return u

    def _scale_vjp_and_logdet_grad(self, u: np.ndarray, g_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_drv = float(u[self.driver_idx])
        u_fib = u[self._fiber_idx]
        phi_v, dphi = self._phi_and_deriv(self.scale_beta * u_drv)
        a = np.exp(phi_v)
        y_fib = self.fiber_chol @ u_fib

        g_x_fib = g_x[self._fiber_idx]
        g_u = np.empty(self.dim, dtype=np.float64)
        g_u[self._fiber_idx] = self.fiber_chol.T @ (a * g_x_fib)
        g_u[self.driver_idx] = self.driver_scale * float(g_x[self.driver_idx]) + float(
            np.dot(g_x_fib * a * y_fib, dphi * self.scale_beta)
        )

        grad_ld = np.zeros(self.dim, dtype=np.float64)
        grad_ld[self.driver_idx] = float(np.dot(dphi, self.scale_beta))
        return g_u, grad_ld

    # --- Full Composed Map T_psi(z) = T_scale(T_radial(z)) ---

    def forward(self, z: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (x = T_psi(z), log |det DT_psi(z)|) for a single vector z in R^d."""
        z = np.asarray(z, dtype=np.float64)
        u, ld1 = self._radial_forward(z)
        x, ld2 = self._scale_forward(u)
        return x, ld1 + ld2

    def forward_batch(self, Z: np.ndarray) -> np.ndarray:
        """Push a batch Z of shape (N, d) forward through T_psi."""
        Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
        return np.array([self.forward(z)[0] for z in Z], dtype=np.float64)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        """Exact closed-form inverse z = T_psi^{-1}(x)."""
        x = np.asarray(x, dtype=np.float64)
        u = self._scale_inverse(x)
        return self._radial_inverse(u)

    def pullback_log_prob_and_grad(
        self,
        z: np.ndarray,
        target_log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ) -> tuple[float, np.ndarray]:
        """Exact log pi_tilde(z) = log pi(T(z)) + log|det DT(z)| and analytic grad_z."""
        z = np.asarray(z, dtype=np.float64)
        if not np.all(np.isfinite(z)) or float(np.linalg.norm(z)) > 1e6:
            return -np.inf, np.zeros_like(z)
        if self.radial_alpha * float(np.linalg.norm(z)) > 80.0:
            return -np.inf, np.zeros_like(z)
        u, ld1 = self._radial_forward(z)
        if not np.all(np.isfinite(u)):
            return -np.inf, np.zeros_like(z)
        x, ld2 = self._scale_forward(u)
        if not np.all(np.isfinite(x)) or float(np.max(np.abs(x))) > 1e100:
            return -np.inf, np.zeros_like(z)
        with np.errstate(over="ignore", invalid="ignore"):
            try:
                lp_x, g_x = target_log_prob_and_grad(x)
            except OverflowError:
                return -np.inf, np.zeros_like(z)
        if not np.isfinite(lp_x) or not np.all(np.isfinite(g_x)):
            return -np.inf, np.zeros_like(z)
        g_u_x, g_u_ld2 = self._scale_vjp_and_logdet_grad(u, g_x)
        g_z_total, g_z_ld1 = self._radial_vjp_and_logdet_grad(z, g_u_x + g_u_ld2)
        grad_out = g_z_total + g_z_ld1
        if not np.all(np.isfinite(grad_out)):
            return -np.inf, np.zeros_like(z)
        return float(lp_x + ld1 + ld2), grad_out


# ---------------------------------------------------------------------------
# Stage 1 (Pre-Pulse): Automatic Pancake Fitting from Pilot Samples
# ---------------------------------------------------------------------------


def fit_prepulse_pancake(
    pilot_x: np.ndarray,
    enable_scale_layer: bool = True,
    enable_radial_layer: bool = True,
    scale_corr_threshold: float = 0.20,
) -> PancakeDiffeomorphism:
    """Fit frozen LPP pancake diffeomorphism T_psi from cheap pilot draws.

    1. Automatically detects hierarchical scale-driver coordinate i* via correlation
       between x_i and average log-squared residual of other coordinates.
    2. Fits hierarchical scale-sheet parameters (m, s_0, mu_{-i*}, beta, L_sub) via
       Gaussian log-chi^2 unbiased regression + Cholesky whitening of de-scaled fibers.
    3. Fits radial sinh tail-pancake parameter alpha >= 0 via exact 1D Brent MLE
       flattening heavy tails into an optically thin isotropic Gaussian core.
    """
    X = np.asarray(pilot_x, dtype=np.float64)
    n, d = X.shape

    # Step 1: Detect strongest funnel-like scale-driver coordinate
    best_idx = 0
    best_corr = 0.0
    if enable_scale_layer and d >= 2:
        Xc = X - np.median(X, axis=0, keepdims=True)
        log_sq = 0.5 * np.log(Xc**2 + 1e-6)
        for i in range(d):
            xi = X[:, i]
            if np.std(xi) < 1e-8:
                continue
            others = np.delete(log_sq, i, axis=1)
            avg_log_s = np.mean(others, axis=1)
            corr = abs(float(np.corrcoef(xi, avg_log_s)[0, 1]))
            if np.isfinite(corr) and corr > best_corr:
                best_corr = corr
                best_idx = i

    driver_idx = best_idx
    fiber_idx = np.array([j for j in range(d) if j != driver_idx], dtype=np.int64)

    use_scale = False
    if enable_scale_layer and best_corr >= scale_corr_threshold:
        # Robust location/scale on driver
        drv = X[:, driver_idx]
        m_s = float(np.mean(drv))
        s0_s = max(float(np.std(drv)), 1e-3)
        u_drv = (drv - m_s) / s0_s

        # Exact convex heteroscedastic Gaussian MLE for each fiber's scale slope beta_j:
        #   x_{nj} | u_n ~ N(mu_j, sigma_j^2 * exp(2 * beta_j * u_n))
        # Profiling out sigma_j^2(beta) = mean_n(resid_{nj}^2 * exp(-2*beta*u_n)) yields
        # the strictly convex 1D objective:
        #   L(beta) = beta * mean(u) + 0.5 * log(mean_n(resid_{nj}^2 * exp(-2*beta*u_n)))
        # Unlike OLS on log(resid^2 + eps), this optimizes the exact profiled Gaussian
        # heteroscedastic likelihood directly, avoiding log-floor bias and near-zero outliers.
        fib_mean_s = np.median(X[:, fiber_idx], axis=0)
        resid = X[:, fiber_idx] - fib_mean_s[None, :]
        resid2 = np.maximum(resid**2, 1e-30)
        u_mean = float(np.mean(u_drv))
        beta_raw = np.empty(d - 1, dtype=np.float64)
        for j in range(d - 1):
            r2_j = resid2[:, j]
            log_r2_j = np.log(r2_j)

            def prof_nll(b: float) -> float:
                lw = log_r2_j - 2.0 * b * u_drv
                log_sig2 = float(special.logsumexp(lw) - np.log(n))
                return b * u_mean + 0.5 * log_sig2 + 1e-3 * (b * b)

            opt_j = optimize.minimize_scalar(prof_nll, bounds=(-6.0, 6.0), method="bounded")
            beta_raw[j] = float(opt_j.x)

        # Empirical-Bayes pooling across fibers: when >= 3 fibers share consistent scale-coupling
        # sign, shrink noisy per-fiber MLEs slightly toward their median to suppress spurious
        # cross-fiber anisotropy from a short non-oracle pilot.
        if beta_raw.size >= 3:
            b_med = float(np.median(beta_raw))
            if abs(b_med) > 0.15 and np.mean(np.sign(beta_raw) == np.sign(b_med)) >= 0.75:
                beta_s = 0.35 * beta_raw + 0.65 * b_med
            else:
                beta_s = beta_raw
        else:
            beta_s = beta_raw

        # De-scale fiber residuals and compute Cholesky factor (using trimmed/robust scale to ignore outliers)
        phi_v = 12.0 * np.tanh((u_drv[:, None] * beta_s[None, :]) / 12.0)
        descaled = resid * np.exp(-phi_v)
        q_lo = np.quantile(descaled, 0.01, axis=0)
        q_hi = np.quantile(descaled, 0.99, axis=0)
        descaled_clip = np.clip(descaled, q_lo, q_hi)
        cov_fib_s = np.cov(descaled_clip.T) if d > 2 else np.array([[np.var(descaled_clip)]])
        cov_fib_s = np.atleast_2d(cov_fib_s) + 1e-4 * np.eye(d - 1)
        fiber_chol_s = linalg.cholesky(cov_fib_s, lower=True)

        # Model-selection gate: compare pullback standard-normal NLL of scale-sheet vs pure affine
        # Prevents false funnel activation on curved non-funnel geometries like Banana
        map_scale = PancakeDiffeomorphism(
            dim=d,
            driver_idx=driver_idx,
            driver_mean=m_s,
            driver_scale=s0_s,
            fiber_mean=fib_mean_s,
            fiber_chol=fiber_chol_s,
            scale_beta=beta_s,
            radial_alpha=0.0,
        )
        u_scale = np.array([map_scale._scale_inverse(x) for x in X], dtype=np.float64)
        ld_scale = np.array([map_scale._scale_forward(u)[1] for u in u_scale], dtype=np.float64)
        nll_scale = float(np.mean(0.5 * np.sum(u_scale**2, axis=-1) + ld_scale))

        # Pure affine reference NLL
        mu_ref = np.mean(X, axis=0)
        cov_ref = np.cov(X.T) + 1e-4 * np.eye(d)
        L_ref = linalg.cholesky(cov_ref, lower=True)
        u_ref = linalg.solve_triangular(L_ref, (X - mu_ref).T, lower=True).T
        ld_ref = float(np.sum(np.log(np.diag(L_ref))))
        nll_affine = float(np.mean(0.5 * np.sum(u_ref**2, axis=-1)) + ld_ref)

        # Model-selection gate: compare pullback standard-normal NLL of scale-sheet vs pure affine,
        # and verify the candidate scale driver is unimodal/approximately symmetric (not a hard-walled
        # chi-square banana coordinate where the fiber is bimodal rather than heteroscedastic Gaussian).
        drv_skew = float(np.mean(u_drv**3))
        if abs(drv_skew) < 1.2 and nll_scale < nll_affine - 0.15:
            use_scale = True
            m, s0, fib_mean, fiber_chol, beta = m_s, s0_s, fib_mean_s, fiber_chol_s, beta_s

    if not use_scale:
        # Block-diagonal affine whitening fallback (no funnel scale coupling: beta = 0).
        # Whitens driver_idx as a scalar and fiber_idx via lower-triangular Cholesky on the
        # robust trimmed core (ignoring cross-covariance between driver_idx and fiber_idx).
        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med[None, :]), axis=0) * 1.4826 + 1e-4
        z_rob = (X - med[None, :]) / mad[None, :]
        r_rob = np.linalg.norm(z_rob, axis=-1)
        keep = r_rob <= np.quantile(r_rob, 0.85)
        X_core = X[keep] if np.sum(keep) > max(2 * d, 20) else X
        mu_all = np.mean(X_core, axis=0)
        cov_all = np.cov(X_core.T) + 1e-4 * np.eye(d)
        m = float(mu_all[driver_idx])
        s0 = float(np.sqrt(cov_all[driver_idx, driver_idx]))
        fib_mean = mu_all[fiber_idx]
        cov_fib = cov_all[np.ix_(fiber_idx, fiber_idx)]
        fiber_chol = linalg.cholesky(cov_fib, lower=True)
        beta = np.zeros(d - 1, dtype=np.float64)

    # Step 2: Fit radial sinh tail-pancake parameter alpha >= 0 on scale-whitened pilot u = T_scale^{-1}(x)
    temp_map = PancakeDiffeomorphism(
        dim=d,
        driver_idx=driver_idx,
        driver_mean=m,
        driver_scale=s0,
        fiber_mean=fib_mean,
        fiber_chol=fiber_chol,
        scale_beta=beta,
        radial_alpha=0.0,
    )
    U = np.array([temp_map._scale_inverse(x) for x in X], dtype=np.float64)
    R = np.linalg.norm(U, axis=-1)

    alpha_opt = 0.0
    if enable_radial_layer:
        # Minimize negative log-likelihood of standard normal pullback under T_radial(z; alpha):
        # nll(alpha) = mean_i [ 0.5 * r_i^2 + log|det DT_radial(z_i; alpha)| ],  r_i = arcsinh(alpha R_i)/alpha
        def radial_nll(alpha: float) -> float:
            if alpha <= 1e-7:
                return float(0.5 * np.mean(R**2))
            r = np.arcsinh(alpha * R) / alpha
            ar = alpha * r
            # sinh(ar) / ar = (alpha * R) / ar = R / r
            s = np.where(r > 1e-12, R / np.maximum(r, 1e-12), 1.0)
            # cosh(ar) = sqrt(1 + (alpha * R)^2)
            log_cosh = 0.5 * np.log1p((alpha * R) ** 2)
            log_det = log_cosh + (d - 1) * np.log(np.maximum(s, 1.0))
            return float(np.mean(0.5 * (r**2) + log_det))

        # Compare sinh radial pancake against the optimal *free-scale* isotropic Gaussian
        # baseline (min_s [0.5 * mean(R^2)/s^2 + d*log(s)] = 0.5*d*(1 + log(mean(R^2)/d))),
        # so a mildly under-estimated trimmed-core scale cannot falsely trigger radial stretching
        # on light-tailed curved geometries like Banana while genuine Student-t heavy tails pass easily.
        mean_r2 = max(float(np.mean(R**2)), 1e-12)
        nll_gauss_free_scale = 0.5 * d * (1.0 + float(np.log(mean_r2 / d)))
        res = optimize.minimize_scalar(radial_nll, bounds=(0.0, 1.0), method="bounded")
        if res.fun < nll_gauss_free_scale - 0.12:
            alpha_opt = float(res.x)

    return PancakeDiffeomorphism(
        dim=d,
        driver_idx=driver_idx,
        driver_mean=m,
        driver_scale=s0,
        fiber_mean=fib_mean,
        fiber_chol=fiber_chol,
        scale_beta=beta,
        radial_alpha=alpha_opt,
    )


# ---------------------------------------------------------------------------
# Stage 2 (Main-Pulse): Exact HMC & Diagnostics
# ---------------------------------------------------------------------------


@dataclass
class HMCResult:
    samples: np.ndarray  # (n_samples, d) in original target space x
    accept_rate: float
    divergence_rate: float
    ess_per_coord: np.ndarray
    min_ess: float
    log_radius_ess: float  # ESS of log(||x||_2 + 1e-12), well-defined even when Var(x) = inf (nu <= 2)
    total_grads: int  # Total target gradient evaluations (including warmup & any Stage-1 pilot)
    mean: np.ndarray
    var: np.ndarray


def estimate_ess_1d(x: np.ndarray) -> float:
    """FFT autocorrelation ESS estimator (Geyer initial positive sequence)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 10:
        return float(n)
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc) / n)
    if var < 1e-16:
        return 1.0
    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=n_fft)
    acf = np.fft.irfft(f * np.conj(f), n=n_fft)[:n]
    acf /= acf[0]
    # Initial positive pair sum (Geyer IPS)
    tau = 1.0
    for k in range(1, n // 2):
        pair = float(acf[2 * k - 1] + acf[2 * k])
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    return float(max(1.0, min(n, n / max(tau, 1.0))))


def run_hmc(
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    q0: np.ndarray,
    step_size: float,
    n_leapfrog: int,
    n_samples: int,
    n_warmup: int,
    rng: np.random.Generator,
    adapt_step: bool = True,
    target_acc: float = 0.80,
) -> HMCResult:
    """Exact Velocity-Verlet HMC with optional warmup-only dual-averaging step-size adaptation."""
    q = np.asarray(q0, dtype=np.float64).copy()
    d = q.size
    lp, grad = log_prob_and_grad(q)
    eps = float(step_size)

    # Dual averaging state (active ONLY during warmup; frozen during sampling!)
    log_eps = np.log(eps)
    log_eps_bar = log_eps
    mu_da = np.log(10.0 * eps)
    H_bar = 0.0
    gamma_da, t0_da, kappa_da = 0.05, 10.0, 0.75

    total = n_warmup + n_samples
    samples = np.empty((n_samples, d), dtype=np.float64)
    n_acc = 0
    n_div = 0
    total_grads = 1  # Initial gradient evaluation

    for it in range(total):
        cur_eps = eps if it < n_warmup else float(np.exp(log_eps_bar)) if adapt_step else eps
        # Mild step-size & trajectory-length jitter prevents 2*pi harmonic U-turn resonance while staying exact
        h = cur_eps * float(rng.uniform(0.85, 1.15))
        n_steps = int(rng.integers(max(2, n_leapfrog // 2), n_leapfrog + 1)) if it >= n_warmup else n_leapfrog
        p0 = rng.standard_normal(size=d)
        H0 = -lp + 0.5 * float(np.dot(p0, p0))

        q_prop = q.copy()
        p_prop = p0.copy()
        g_prop = grad.copy()
        diverged = False

        # Velocity-Verlet leapfrog
        p_prop += 0.5 * h * g_prop
        for step in range(n_steps):
            q_prop += h * p_prop
            lp_prop, g_prop = log_prob_and_grad(q_prop)
            total_grads += 1
            if not np.isfinite(lp_prop) or not np.all(np.isfinite(g_prop)):
                diverged = True
                break
            if step < n_steps - 1:
                p_prop += h * g_prop
            else:
                p_prop += 0.5 * h * g_prop

        if diverged or not np.all(np.isfinite(p_prop)) or float(np.max(np.abs(p_prop))) > 1e100:
            diverged = True
            alpha = 0.0
            dH = np.inf
        else:
            H1 = -lp_prop + 0.5 * float(np.dot(p_prop, p_prop))
            dH = H1 - H0
            if not np.isfinite(dH) or abs(dH) > 1000.0:
                diverged = True
                alpha = 0.0
            else:
                alpha = float(min(1.0, np.exp(-max(dH, 0.0))))

        if not diverged and rng.uniform() < alpha:
            q = q_prop
            lp = lp_prop
            grad = g_prop
            if it >= n_warmup:
                n_acc += 1
        if diverged and it >= n_warmup:
            n_div += 1

        if it < n_warmup and adapt_step:
            m_it = it + 1
            w_da = 1.0 / (m_it + t0_da)
            H_bar = (1.0 - w_da) * H_bar + w_da * (target_acc - alpha)
            log_eps = mu_da - (np.sqrt(m_it) / gamma_da) * H_bar
            log_eps = float(np.clip(log_eps, np.log(1e-4), np.log(0.60)))
            m_pow = m_it ** (-kappa_da)
            log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar
            eps = float(np.exp(log_eps))

        if it >= n_warmup:
            samples[it - n_warmup] = q

    ess = np.array([estimate_ess_1d(samples[:, j]) for j in range(d)], dtype=np.float64)
    log_r = np.log(np.linalg.norm(samples, axis=-1) + 1e-12)
    return HMCResult(
        samples=samples,
        accept_rate=float(n_acc / max(n_samples, 1)),
        divergence_rate=float(n_div / max(n_samples, 1)),
        ess_per_coord=ess,
        min_ess=float(np.min(ess)),
        log_radius_ess=estimate_ess_1d(log_r),
        total_grads=total_grads,
        mean=np.mean(samples, axis=0),
        var=np.var(samples, axis=0),
    )


def run_prepulse_pilot(
    target: DiffTarget,
    n_pilot: int = 600,
    n_burnin: int = 200,
    step_size: float = 0.12,
    n_leapfrog: int = 6,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int]:
    """Genuine non-oracle Stage-1 Pre-Pulse pilot: short 4-chain HMC warmup on raw target.

    Runs 4 short independent chains from mild N(0, 0.5^2 I) starts (same total sample/grad
    budget as 2 longer chains) so Stage 1 reliably explores scale variation without getting
    trapped by a single unlucky initial neck draw. Returns (pilot_samples, total_grads).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    n_chains = 4
    per_chain = max(n_pilot // n_chains, 40)
    burn_per = max(n_burnin // n_chains, 40)
    clouds = []
    grads = 0
    for _ in range(n_chains):
        q0 = rng.normal(0.0, 0.5, size=target.dim)
        res = run_hmc(
            target.log_prob_and_grad,
            q0=q0,
            step_size=step_size,
            n_leapfrog=n_leapfrog,
            n_samples=per_chain,
            n_warmup=burn_per,
            rng=np.random.default_rng(int(rng.integers(0, 2**31 - 1))),
            adapt_step=True,
            target_acc=0.80,
        )
        clouds.append(res.samples)
        grads += res.total_grads
    return np.vstack(clouds), grads


def run_lpp_pancake_hmc(
    target: DiffTarget,
    pilot_x: np.ndarray | None = None,
    n_samples: int = 2000,
    n_warmup: int = 400,
    step_size: float = 0.25,
    n_leapfrog: int = 8,
    rng: np.random.Generator | None = None,
    target_acc: float = 0.80,
    n_pilot: int = 600,
    n_pilot_burnin: int = 200,
) -> tuple[HMCResult, PancakeDiffeomorphism]:
    """Two-stage LPP Pre-Pulse + Main-Pulse HMC (strictly T2 exact once Stage 1 freezes).

    If pilot_x is None (default), runs a genuine non-oracle Stage-1 HMC warmup pilot
    and charges its gradient evaluations into total_grads.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    pilot_grads = 0
    if pilot_x is None:
        pilot_x, pilot_grads = run_prepulse_pilot(
            target, n_pilot=n_pilot, n_burnin=n_pilot_burnin, rng=rng
        )
    # Stage 1: Pre-Pulse fits & freezes T_psi
    pancake = fit_prepulse_pancake(pilot_x)

    # Stage 2: Main-Pulse runs exact HMC on frozen pullback log pi_tilde(z)
    def pullback_fn(z: np.ndarray) -> tuple[float, np.ndarray]:
        return pancake.pullback_log_prob_and_grad(z, target.log_prob_and_grad)

    z0 = rng.standard_normal(size=target.dim) * 0.5
    hmc_z = run_hmc(
        pullback_fn,
        q0=z0,
        step_size=step_size,
        n_leapfrog=n_leapfrog,
        n_samples=n_samples,
        n_warmup=n_warmup,
        rng=rng,
        adapt_step=True,
        target_acc=target_acc,
    )
    # Exact pushforward x = T_psi(z)
    x_samples = pancake.forward_batch(hmc_z.samples)
    ess_x = np.array([estimate_ess_1d(x_samples[:, j]) for j in range(target.dim)], dtype=np.float64)
    log_r = np.log(np.linalg.norm(x_samples, axis=-1) + 1e-12)
    res_x = HMCResult(
        samples=x_samples,
        accept_rate=hmc_z.accept_rate,
        divergence_rate=hmc_z.divergence_rate,
        ess_per_coord=ess_x,
        min_ess=float(np.min(ess_x)),
        log_radius_ess=estimate_ess_1d(log_r),
        total_grads=pilot_grads + hmc_z.total_grads,
        mean=np.mean(x_samples, axis=0),
        var=np.var(x_samples, axis=0),
    )
    return res_x, pancake
