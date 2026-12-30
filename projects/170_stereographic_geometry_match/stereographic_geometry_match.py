"""Sub-Cauchy Stereographic Geometry-Matching Sampler (Wild DNA #170, T2 MH-exact).

Maps R^d onto the d-dimensional unit sphere S^d subset R^{d+1} minus the North Pole
N = (0, ..., 0, 1) via a closed-form generalized sub-Cauchy stereographic projection
Phi_{mu, R, L, gamma}: R^d -> S^d \\ {N} with location mu, radius R > 0, unit-det
Cholesky shape factor L (Sigma = L L^T), and tail-compactification exponent
gamma in (0, 1] (gamma = 1 recovers the classical conformal stereographic map):

    1. Affine whitening:     y = L^{-1}(x - mu),   v = ||y||^2 / R^2
    2. Closed-form warp:     u = (1 + v / gamma)^gamma - 1
    3. Stereographic lift:   z = ( 2 sqrt(u) / (1 + u) * (y / ||y||),  (u - 1) / (u + 1) ) in S^d

with exact closed-form inverse from S^d \\ {N}:

    u = ||z_{1:d}||^2 / (1 - z_{d+1})^2 = (1 + z_{d+1}) / (1 - z_{d+1})
    v = gamma * ((1 + u)^{1 / gamma} - 1)
    y = R * sqrt(v / u) * z_{1:d} / (1 - z_{d+1}),     x = mu + L y

and exact closed-form log-Jacobian pullback from Lebesgue measure dx to spherical
surface measure d sigma(z):

    log |dx / d sigma(z)| = log |det L|
                          + d * log(R / (1 - z_{d+1}))
                          + (d / 2 - 1) * log(v / u)
                          + (1 / gamma - 1) * log(1 + u).

Why gamma < 1 matters in d > nu:
For a d-dimensional Student-t / Cauchy target pi(x) ~ r^{-(nu + d)}, classical
stereographic projection (gamma = 1) produces pi_S(z) ~ r^{d - nu} -> +infty at the
North Pole whenever nu < d (e.g., 10D Cauchy has an r^9 North Pole spike!). Setting
gamma = min(1, nu / d) cancels the North Pole divergence identically (pi_S(z) = O(1)
at BOTH South and North Poles), enabling uniform ergodicity and dramatic tail-mixing
wins over flat RWM/HMC.

An AIR (Adapting Increasingly Rarely) warmup matches (mu, R, Sigma, gamma) toward
uniformity on S^d using robust median location, Tyler's M-estimator for scatter
(consistent even for Cauchy nu = 1), and dispersion-minimizing (R, gamma), then
freezes the projection for strictly T2 MH-exact post-warmup sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize


@dataclass
class StereographicProjection:
    """Closed-form sub-Cauchy stereographic projection Phi_{mu, R, L, gamma}: R^d -> S^d \\ {N}."""

    mu: np.ndarray  # (d,)
    radius: float  # R > 0
    chol: np.ndarray  # (d, d) lower-triangular shape factor (Sigma = L L^T)
    gamma: float = 1.0  # Tail exponent in (0, 1]; gamma = 1.0 is classical conformal map

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, dtype=np.float64)
        self.radius = float(self.radius)
        self.chol = np.asarray(self.chol, dtype=np.float64)
        self.gamma = float(self.gamma)
        self.dim = int(self.mu.shape[0])
        if self.chol.shape != (self.dim, self.dim):
            raise ValueError(f"chol shape {self.chol.shape} != ({self.dim}, {self.dim})")
        if self.radius <= 0.0 or not np.isfinite(self.radius):
            raise ValueError(f"radius must be finite positive, got {self.radius}")
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        self.log_det_chol = float(np.sum(np.log(np.abs(np.diag(self.chol)))))

    @classmethod
    def identity(cls, dim: int, radius: float = 1.0, gamma: float = 1.0) -> "StereographicProjection":
        return cls(mu=np.zeros(dim), radius=radius, chol=np.eye(dim), gamma=gamma)

    def to_sphere(self, x: np.ndarray) -> np.ndarray:
        """Exact closed-form map x in R^d -> z in S^d \\ {N}."""
        y = solve_triangular(self.chol, x - self.mu, lower=True)
        r2 = float(np.dot(y, y))
        if r2 == 0.0:
            z = np.zeros(self.dim + 1, dtype=np.float64)
            z[self.dim] = -1.0
            return z
        R = self.radius
        v = r2 / (R * R)
        if self.gamma == 1.0:
            u = v
        else:
            u = float(np.expm1(self.gamma * np.log1p(v / self.gamma)))
        r = float(np.sqrt(r2))
        sqrt_u = float(np.sqrt(max(u, 0.0)))
        denom = 1.0 + u
        z = np.empty(self.dim + 1, dtype=np.float64)
        z[: self.dim] = (2.0 * sqrt_u / denom) * (y / r)
        z[self.dim] = (u - 1.0) / denom
        z /= float(np.linalg.norm(z))
        return z

    def from_sphere(self, z: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Exact closed-form inverse z in S^d \\ {N} -> (x, log|dx / d sigma(z)|, valid)."""
        denom = 1.0 - float(z[self.dim])
        if denom <= 1e-14:
            return np.full(self.dim, np.nan), -np.inf, False

        z_lat = z[: self.dim]
        u = float(np.dot(z_lat, z_lat)) / (denom * denom)

        if self.gamma == 1.0 or u < 1e-15:
            ratio_vu = 1.0
            log_warp = 0.0
        else:
            log1p_u = float(np.log1p(u))
            expo = log1p_u / self.gamma
            if expo > 500.0:
                return np.full(self.dim, np.nan), -np.inf, False
            v = self.gamma * float(np.expm1(expo))
            ratio_vu = v / u
            if not np.isfinite(ratio_vu) or ratio_vu <= 0.0:
                return np.full(self.dim, np.nan), -np.inf, False
            log_warp = (0.5 * self.dim - 1.0) * float(np.log(ratio_vu)) + (
                1.0 / self.gamma - 1.0
            ) * log1p_u

        y = (self.radius * float(np.sqrt(ratio_vu)) / denom) * z_lat
        x = self.mu + self.chol @ y
        if not np.all(np.isfinite(x)):
            return np.full(self.dim, np.nan), -np.inf, False

        log_jac = (
            self.log_det_chol
            + self.dim * (np.log(self.radius) - np.log(denom))
            + log_warp
        )
        return x, float(log_jac), True

    def log_jacobian_from_sphere(self, z: np.ndarray) -> float:
        """Exact log |dx / d sigma(z)|."""
        _, log_jac, _ = self.from_sphere(z)
        return log_jac

    def log_pi_sphere(self, z: np.ndarray, log_prob_x: Callable[[np.ndarray], float]) -> float:
        """Pushed-forward log density on S^d w.r.t. uniform surface measure."""
        x, log_jac, ok = self.from_sphere(z)
        if not ok:
            return -np.inf
        lp = float(log_prob_x(x))
        if not np.isfinite(lp):
            return -np.inf
        return lp + log_jac


def geodesic_tangent_proposal(
    z: np.ndarray,
    step_size: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact symmetric geodesic exponential-map proposal on S^d."""
    v = rng.normal(0.0, step_size, size=z.shape[0])
    v_perp = v - float(np.dot(v, z)) * z
    theta = float(np.linalg.norm(v_perp))
    if theta < 1e-15:
        return z.copy()
    z_prop = np.cos(theta) * z + np.sin(theta) * (v_perp / theta)
    z_prop /= float(np.linalg.norm(z_prop))
    return z_prop


def tyler_m_scatter(
    samples: np.ndarray,
    mu: np.ndarray,
    n_iter: int = 25,
    shrinkage: float = 0.05,
) -> np.ndarray:
    """Regularized Tyler's M-estimator for scatter (consistent even for Cauchy nu=1)."""
    X = samples - mu[None, :]
    n, d = X.shape
    if n < d + 2:
        return np.eye(d, dtype=np.float64)

    mad = np.median(np.abs(X), axis=0)
    scales = np.maximum(mad * 1.4826, 1e-3)
    S = np.diag(scales**2)
    S /= np.exp(np.linalg.slogdet(S)[1] / d)

    eye = np.eye(d, dtype=np.float64)
    for _ in range(n_iter):
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            S = 0.9 * S + 0.1 * eye
            L = np.linalg.cholesky(S)
        Y = solve_triangular(L, X.T, lower=True).T
        maha2 = np.sum(Y**2, axis=1)
        valid = maha2 > 1e-12
        if not np.any(valid):
            break
        w = (d / maha2[valid])[:, None]
        S_new = (X[valid].T @ (w * X[valid])) / np.sum(valid)
        S_new = 0.5 * (S_new + S_new.T)
        trace_scale = float(np.trace(S_new)) / d
        S_new = (1.0 - shrinkage) * S_new + shrinkage * max(trace_scale, 1e-6) * eye
        sign, logdet = np.linalg.slogdet(S_new)
        if sign <= 0 or not np.isfinite(logdet):
            break
        S_new /= np.exp(logdet / d)
        if np.max(np.abs(S_new - S)) < 1e-5:
            S = S_new
            break
        S = S_new
    return S


def fit_geometry_match(
    samples: np.ndarray,
    log_probs: np.ndarray,
    log_prob_fn: Callable[[np.ndarray], float] | None = None,
    shrinkage: float = 0.08,
    seed: int = 0,
) -> StereographicProjection:
    """Match (mu, R, Sigma, gamma) toward spherical uniformity on S^d.

    Uses robust median location, Tyler's M-estimator for scatter, and (when
    `log_prob_fn` is provided) a small radial probe grid spanning 0.2x..200x
    the median radius so the tail-compactification exponent `gamma` is matched
    accurately across both bulk and extreme tails.
    """
    d = samples.shape[1]
    mu = np.median(samples, axis=0)
    Sigma = tyler_m_scatter(samples, mu, n_iter=25, shrinkage=shrinkage)
    chol = np.linalg.cholesky(Sigma)

    Y = solve_triangular(chol, (samples - mu[None, :]).T, lower=True).T
    r2 = np.sum(Y**2, axis=1)
    r = np.sqrt(r2)
    r_med = float(max(np.median(r), 0.1))

    finite = np.isfinite(log_probs) & (r > 1e-9)
    lp_f = log_probs[finite]
    r2_f = r2[finite]

    if len(lp_f) < 30:
        return StereographicProjection(mu=mu, radius=r_med, chol=chol, gamma=1.0)

    if len(lp_f) > 400:
        idx = np.linspace(0, len(lp_f) - 1, 400, dtype=int)
        lp_sub = lp_f[idx]
        r2_sub = r2_f[idx]
    else:
        lp_sub = lp_f
        r2_sub = r2_f

    # Radial tail probes: ~24 cheap log_prob evaluations spanning bulk to far tail
    # so sub-Cauchy tail exponent gamma is identified even before chain reaches r >> 10
    probe_r2_list: list[float] = []
    probe_lp_list: list[float] = []
    if log_prob_fn is not None:
        rng_p = np.random.default_rng(seed)
        radii_grid = r_med * np.array([0.2, 0.5, 1.0, 2.5, 8.0, 25.0, 100.0, 400.0])
        for _ in range(3):
            u_dir = rng_p.standard_normal(d)
            u_dir /= float(np.linalg.norm(u_dir)) + 1e-12
            for rad in radii_grid:
                x_p = mu + chol @ (rad * u_dir)
                lp_p = float(log_prob_fn(x_p))
                if np.isfinite(lp_p) and lp_p > float(np.median(lp_sub)) - 120.0:
                    probe_r2_list.append(float(rad * rad))
                    probe_lp_list.append(lp_p)

    # Combine bulk samples with tail probes (equal weight to tail probes if polynomial tail exists)
    has_heavy_tail = False
    if len(probe_r2_list) >= 8:
        pr2 = np.asarray(probe_r2_list, dtype=np.float64)
        plp = np.asarray(probe_lp_list, dtype=np.float64)
        # Check if far-tail points (r >= 8 * r_med) have polynomial (non-Gaussian) decay
        far = pr2 >= (7.0 * r_med) ** 2
        if np.sum(far) >= 4:
            # Estimate log-log decay rate: for t_nu, -d(log pi)/d(log r) = nu + d < 2*d
            lr_far = 0.5 * np.log(pr2[far])
            neg_lp_far = -plp[far]
            if float(np.var(lr_far)) > 0.1:
                slope = float(np.cov(lr_far, neg_lp_far)[0, 1] / np.var(lr_far))
                if 0.5 * d < slope < 1.95 * d:
                    has_heavy_tail = True

    gamma_min = max(0.05, 0.5 / d)

    def _jac_vec(r2_arr: np.ndarray, R_val: float, gam: float) -> np.ndarray:
        v = r2_arr / (R_val * R_val)
        if gam >= 0.9999:
            return d * np.log1p(v)
        log1p_u = gam * np.log1p(v / gam)
        u = np.expm1(log1p_u)
        ratio = np.where(u > 1e-12, v / np.maximum(u, 1e-12), 1.0)
        return (
            d * log1p_u
            + (0.5 * d - 1.0) * np.log(ratio)
            + (1.0 / gam - 1.0) * log1p_u
        )

    def eval_flatness(params: np.ndarray) -> float:
        log_R, gam = float(params[0]), float(params[1])
        if not (gamma_min <= gam <= 1.0):
            return 1e9
        R_val = float(np.exp(log_R))
        vals = lp_sub + _jac_vec(r2_sub, R_val, gam)
        if not np.all(np.isfinite(vals)):
            return 1e9
        lo, hi = np.quantile(vals, [0.02, 0.98])
        core = vals[(vals >= lo) & (vals <= hi)]
        loss = float(np.var(core)) if len(core) >= 10 else float(np.var(vals))
        if has_heavy_tail:
            p_vals = plp + _jac_vec(pr2, R_val, gam)
            if not np.all(np.isfinite(p_vals)):
                return 1e9
            loss += float(np.var(p_vals))
        return loss

    lo_lr = np.log(max(0.15 * r_med, 0.25))
    hi_lr = np.log(max(2.5 * r_med, 1.0))

    best_x = np.array([np.log(r_med), 1.0])
    best_val = eval_flatness(best_x)
    starts = [
        (1.0, 1.0),
        (0.6, min(0.5, max(gamma_min, 2.0 / d))),
        (0.4, max(gamma_min, 1.0 / d)),
    ]
    for r_fac, g0 in starts:
        x0 = np.array([np.clip(np.log(r_fac * r_med), lo_lr, hi_lr), g0])
        res = minimize(
            eval_flatness,
            x0,
            method="L-BFGS-B",
            bounds=[(lo_lr, hi_lr), (gamma_min, 1.0)],
            options={"maxiter": 30},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = res.x

    R_opt = float(np.exp(best_x[0]))
    gamma_opt = float(best_x[1])
    if gamma_opt > 0.97 or not has_heavy_tail:
        if not has_heavy_tail:
            # Re-optimize R at gamma=1.0 for light-tailed targets (Gaussian / Funnel)
            res_r = minimize(
                lambda lr: eval_flatness(np.array([lr[0], 1.0])),
                np.array([np.log(r_med)]),
                method="L-BFGS-B",
                bounds=[(lo_lr, hi_lr)],
            )
            R_opt = float(np.exp(res_r.x[0]))
        gamma_opt = 1.0
    return StereographicProjection(mu=mu, radius=R_opt, chol=chol, gamma=gamma_opt)


@dataclass
class StereographicConfig:
    """Configuration for Sub-Cauchy Stereographic Geometry-Matching Sampler."""

    step_size: float = 0.7
    target_accept: float = 0.30
    air_epochs: int = 5
    air_base_steps: int = 140
    air_beta: float = 1.4
    adapt_geometry: bool = True
    north_pole_eps: float = 1e-14


@dataclass
class StereographicResult:
    """Samples and diagnostics returned by `StereographicSampler.sample`."""

    samples: np.ndarray
    sphere_samples: np.ndarray
    accept_rate: float
    projection: StereographicProjection
    step_size: float
    north_pole_crossings: int
    air_epoch_lengths: list[int]


class StereographicSampler:
    """T2 MH-exact Sub-Cauchy Stereographic Projection Sampler with AIR geometry matching."""

    def __init__(
        self,
        log_prob: Callable[[np.ndarray], float],
        dim: int,
        projection: StereographicProjection | None = None,
        config: StereographicConfig | None = None,
    ) -> None:
        self.log_prob = log_prob
        self.dim = int(dim)
        # Mild conservative initial gamma = min(1, 2/d) avoids North Pole trapping in Epoch 1
        default_gamma = min(1.0, 2.0 / self.dim) if self.dim >= 4 else 1.0
        self.projection = projection or StereographicProjection.identity(
            self.dim, radius=np.sqrt(self.dim), gamma=default_gamma
        )
        self.config = config or StereographicConfig()

    def _mh_step(
        self,
        x: np.ndarray,
        z: np.ndarray,
        lp_x: float,
        log_jac_x: float,
        proj: StereographicProjection,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
        z_prop = geodesic_tangent_proposal(z, step_size, rng)
        if 1.0 - float(z_prop[self.dim]) <= self.config.north_pole_eps:
            return x, z, lp_x, log_jac_x, False

        x_prop, log_jac_prop, ok = proj.from_sphere(z_prop)
        if not ok:
            return x, z, lp_x, log_jac_x, False
        lp_prop = float(self.log_prob(x_prop))
        if not np.isfinite(lp_prop):
            return x, z, lp_x, log_jac_x, False

        log_alpha = (lp_prop + log_jac_prop) - (lp_x + log_jac_x)
        if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
            return x_prop, z_prop, lp_prop, log_jac_prop, True
        return x, z, lp_x, log_jac_x, False

    def sample(
        self,
        x_init: np.ndarray,
        n_samples: int,
        seed: int = 0,
    ) -> StereographicResult:
        """Run AIR geometry-matching warmup followed by strictly frozen T2 exact sampling."""
        rng = np.random.default_rng(seed)
        proj = self.projection
        step_size = float(self.config.step_size)

        x = np.array(x_init, dtype=np.float64, copy=True)
        z = proj.to_sphere(x)
        lp_x = float(self.log_prob(x))
        log_jac_x = proj.log_jacobian_from_sphere(z)

        # Phase 1: AIR (Adapting Increasingly Rarely) warmup
        air_epoch_lengths: list[int] = []
        if self.config.adapt_geometry and self.config.air_epochs > 0:
            step_size = float(self.config.step_size / np.sqrt(max(1.0, self.dim / 2.0)))
            history_x: list[np.ndarray] = []
            history_lp: list[float] = []
            for k in range(1, self.config.air_epochs + 1):
                epoch_len = int(round(self.config.air_base_steps * (k ** self.config.air_beta)))
                air_epoch_lengths.append(epoch_len)
                acc_k = 0
                for _ in range(epoch_len):
                    x, z, lp_x, log_jac_x, acc = self._mh_step(
                        x, z, lp_x, log_jac_x, proj, step_size, rng
                    )
                    acc_k += int(acc)
                    history_x.append(x.copy())
                    history_lp.append(lp_x)

                acc_rate_k = acc_k / max(1, epoch_len)
                step_size *= float(np.exp(1.2 * (acc_rate_k - self.config.target_accept)))
                step_size = float(np.clip(step_size, 0.01, 2.0))

                # Update (mu, R, Sigma, gamma) at AIR boundaries (freeze before final epoch
                # so the final epoch calibrates step_size on the exact frozen projection)
                if k < self.config.air_epochs and len(history_x) >= max(40, 4 * self.dim):
                    keep_from = int(0.35 * len(history_x)) if k >= 2 else 0
                    proj = fit_geometry_match(
                        np.asarray(history_x[keep_from:]),
                        np.asarray(history_lp[keep_from:]),
                        log_prob_fn=self.log_prob,
                        seed=seed + k * 17,
                    )
                    z = proj.to_sphere(x)
                    log_jac_x = proj.log_jacobian_from_sphere(z)

        # Phase 2: Strictly frozen T2 MH-exact sampling
        samples = np.empty((n_samples, self.dim), dtype=np.float64)
        sphere_samples = np.empty((n_samples, self.dim + 1), dtype=np.float64)
        n_accept = 0
        north_crossings = 0

        for i in range(n_samples):
            z_prev = z
            x, z, lp_x, log_jac_x, acc = self._mh_step(
                x, z, lp_x, log_jac_x, proj, step_size, rng
            )
            if acc:
                n_accept += 1
                if z_prev[self.dim] > 0.5 and z[self.dim] > 0.5 and float(np.dot(z_prev[:-1], z[:-1])) < 0.0:
                    north_crossings += 1
            samples[i] = x
            sphere_samples[i] = z

        self.projection = proj
        return StereographicResult(
            samples=samples,
            sphere_samples=sphere_samples,
            accept_rate=n_accept / max(1, n_samples),
            projection=proj,
            step_size=step_size,
            north_pole_crossings=north_crossings,
            air_epoch_lengths=air_epoch_lengths,
        )


def run_flat_rwm(
    log_prob: Callable[[np.ndarray], float],
    x_init: np.ndarray,
    n_samples: int,
    burn_in: int = 500,
    step_size: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Standard flat-space RWM baseline for tail-mixing comparison."""
    rng = np.random.default_rng(seed)
    x = np.array(x_init, dtype=np.float64, copy=True)
    dim = x.shape[0]
    lp = float(log_prob(x))
    samples = np.empty((n_samples, dim), dtype=np.float64)
    n_acc = 0
    for i in range(burn_in + n_samples):
        prop = x + rng.normal(0.0, step_size, size=dim)
        lp_p = float(log_prob(prop))
        if np.isfinite(lp_p) and np.log(rng.random()) < lp_p - lp:
            x, lp = prop, lp_p
            if i >= burn_in:
                n_acc += 1
        if i >= burn_in:
            samples[i - burn_in] = x
    return samples, n_acc / max(1, n_samples)


def compute_ess_1d(x: np.ndarray, max_lag: int = 250) -> float:
    """Initial positive sequence ESS estimator."""
    n = len(x)
    xc = x - np.mean(x)
    v = float(np.dot(xc, xc)) / n
    if v <= 1e-18:
        return 1.0
    max_lag = min(max_lag, n // 4)
    acf = np.array([float(np.dot(xc[: n - k], xc[k:])) / (n * v) for k in range(1, max_lag + 1)])
    tau = 1.0
    for k in range(0, len(acf) - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    return float(n / max(tau, 1.0))


# ---------------------------------------------------------------------------
# Heavy-tailed Student-t / Cauchy & Funnel targets
# ---------------------------------------------------------------------------


def make_student_t(dim: int, nu: float, rho: float = 0.0, mu: np.ndarray | None = None):
    """Multivariate Student-t (nu=1 is Cauchy) with AR(1) correlation rho."""
    idx = np.arange(dim)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    inv_cov = np.linalg.inv(cov)
    chol = np.linalg.cholesky(cov)
    center = np.zeros(dim) if mu is None else np.asarray(mu, dtype=np.float64)

    def log_prob(x: np.ndarray) -> float:
        d_vec = x - center
        quad = float(d_vec @ inv_cov @ d_vec)
        return -0.5 * (nu + dim) * float(np.log1p(quad / nu))

    def exact_sample(n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, dim)) @ chol.T
        w = rng.chisquare(nu, size=(n, 1)) / nu
        return center[None, :] + z / np.sqrt(w)

    return log_prob, exact_sample


def log_prob_funnel_2d(q: np.ndarray) -> float:
    x, y = float(q[0]), float(q[1])
    if y < -25.0 or y > 25.0:
        return -np.inf
    return -0.5 * (y / 1.35) ** 2 - 0.5 * y - 0.5 * x * x * np.exp(-y)
