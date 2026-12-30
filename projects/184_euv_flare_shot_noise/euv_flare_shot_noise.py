"""184 · EUV Flare-Halo Compensation & Control-Variate Poissonian Photon Shot-Noise MCMC.

Wild DNA gene: At 13.5 nm EUV wavelength, multilayer mirror roughness scatters
energy into a long-range power-law flare halo, while 92 eV photons carry 14x the
energy of 193 nm ArF photons, causing Poissonian shot noise and Line-Edge
Roughness (LER) scaling as 1 / (ILS * sqrt(N_eff)).

Three strictly exact / calibrated inference components (T2 exact + diagnostic):
  (a) Power-Law Flare-Halo Defensive Mixture IS:
        q_def(x) = (1 - eps_flare) q_core(x) + eps_flare q_flare(x)
      with heavy-tailed multivariate Student-t halo q_flare guaranteeing bounded
      importance weights, finite variance, and exact unbiasedness E[Z_hat] = Z.
  (b) Exact Control-Variate Poissonian Photon Estimator + Pseudo-Marginal MH:
      For large-N plate targets log pi(theta) = log p_0(theta) + sum_{i=1}^N l_i(theta),
      expands l_i(theta) via a second-order Taylor control variate l_hat_i(theta)
      with O(1)-in-N sufficient statistics and exact Lagrange remainder bound
      |r_i(theta)| <= M(theta). Poissonian photon thinning K ~ Poisson(lambda)
      produces a strictly nonnegative, strictly unbiased likelihood estimator
      E[L_hat(theta)] = L(theta) touching O(1) data points per step, powering
      strictly T2 exact Pseudo-Marginal Metropolis-Hastings.
  (c) Local Image Log-Slope (ILS * sqrt(N_eff)) Line-Edge Roughness (LER)
      Diagnostic Map: predicts positional uncertainty normal to HPD contours
      sigma_LER(x) ~ 1 / (ILS(x) * sqrt(N_eff)), calibrated empirically on
      Four Modes and Funnel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


# ---------------------------------------------------------------------------
# Targets (2D Atlas Four Modes, Funnel, heavy-tailed Student-t, N-plate Logistic)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target2D:
    name: str
    log_prob: Callable[[np.ndarray], float]
    grad_log_prob: Callable[[np.ndarray], np.ndarray]
    true_log_z: float
    true_mean: np.ndarray
    true_var: np.ndarray


def make_atlas_four_modes() -> Target2D:
    modes = np.array(
        [
            [-2.5, -2.2, 0.42, 0.30],
            [2.5, -2.0, 0.42, 0.25],
            [2.4, 2.3, 0.42, 0.25],
            [-2.2, 2.5, 0.45, 0.20],
        ],
        dtype=np.float64,
    )
    centers = modes[:, :2]
    sigmas = modes[:, 2]
    weights = modes[:, 3]
    inv_s2 = 1.0 / (sigmas * sigmas)
    log_pref = np.log(weights * inv_s2)

    def log_prob(q: np.ndarray) -> float:
        diff = q[None, :] - centers
        terms = log_pref - 0.5 * np.sum(diff * diff, axis=1) * inv_s2
        return float(logsumexp(terms))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        diff = q[None, :] - centers
        terms = log_pref - 0.5 * np.sum(diff * diff, axis=1) * inv_s2
        resp = np.exp(terms - float(logsumexp(terms)))
        return -np.sum((resp * inv_s2)[:, None] * diff, axis=0)

    mean = np.sum(weights[:, None] * centers, axis=0)
    ex2 = np.sum(weights[:, None] * (centers**2 + (sigmas**2)[:, None]), axis=0)
    return Target2D(
        name="four_modes_2d",
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=float(np.log(2.0 * np.pi)),
        true_mean=mean,
        true_var=ex2 - mean**2,
    )


def make_atlas_funnel(sigma_y: float = 1.35) -> Target2D:
    isy2 = 1.0 / (sigma_y * sigma_y)

    def log_prob(q: np.ndarray) -> float:
        x, y = float(q[0]), float(q[1])
        ey_neg = np.exp(np.clip(-y, -40.0, 40.0))
        return -0.5 * y * y * isy2 - 0.5 * y - 0.5 * x * x * ey_neg

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x, y = float(q[0]), float(q[1])
        ey_neg = np.exp(np.clip(-y, -40.0, 40.0))
        return np.array([-x * ey_neg, -y * isy2 - 0.5 + 0.5 * x * x * ey_neg], dtype=np.float64)

    return Target2D(
        name="funnel_2d",
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=float(np.log(2.0 * np.pi * sigma_y)),
        true_mean=np.array([0.0, 0.0]),
        true_var=np.array([float(np.exp(0.5 * sigma_y * sigma_y)), sigma_y * sigma_y]),
    )


def make_atlas_student_t(df: float = 3.0, rho: float = 0.65) -> Target2D:
    """Heavy-tailed correlated 2D Student-t target (stress test for flare-halo IS)."""
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float64)
    inv_cov = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(cov)
    d = 2
    log_z = float(
        gammaln(0.5 * df)
        - gammaln(0.5 * (df + d))
        + 0.5 * d * np.log(df * np.pi)
        + 0.5 * logdet
    )

    def log_prob(q: np.ndarray) -> float:
        quad = float(q @ inv_cov @ q)
        return -0.5 * (df + d) * np.log1p(quad / df)

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        quad = float(q @ inv_cov @ q)
        return -(df + d) / (df + quad) * (inv_cov @ q)

    var_scale = df / (df - 2.0)
    return Target2D(
        name="student_t_2d",
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=log_z,
        true_mean=np.zeros(2),
        true_var=np.array([var_scale, var_scale]),
    )


# ---------------------------------------------------------------------------
# (a) Power-Law Flare-Halo Defensive Mixture Importance Sampling (T2 exact)
# ---------------------------------------------------------------------------


def _mvn_logpdf_batch(X: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> np.ndarray:
    diff = (X - mean[None, :]).T
    sol = np.linalg.solve(chol, diff)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    d = X.shape[1]
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + np.sum(sol * sol, axis=0))


def _mvt_logpdf_batch(
    X: np.ndarray, mean: np.ndarray, chol: np.ndarray, df: float
) -> np.ndarray:
    diff = (X - mean[None, :]).T
    sol = np.linalg.solve(chol, diff)
    quad = np.sum(sol * sol, axis=0)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    d = X.shape[1]
    norm = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * logdet
    )
    return norm - 0.5 * (df + d) * np.log1p(quad / df)


@dataclass
class FlareDefensiveISResult:
    samples: np.ndarray
    log_weights: np.ndarray
    weights: np.ndarray
    log_z: float
    mean: np.ndarray
    var: np.ndarray
    ess: float
    max_weight: float
    flare_fraction: float


class FlareDefensiveIS:
    """Power-law flare-halo defensive mixture importance sampler (T2 strictly unbiased).

    q(x) = (1 - eps_flare) * q_core(x) + eps_flare * q_flare(x)
    where q_core is a Gaussian (or Gaussian mixture) core and q_flare is a heavy-tailed
    power-law Student-t halo (df <= 2.5).
    """

    def __init__(
        self,
        core_means: np.ndarray,
        core_covs: np.ndarray,
        core_weights: np.ndarray | None = None,
        flare_mean: np.ndarray | None = None,
        flare_cov: np.ndarray | None = None,
        flare_df: float = 2.0,
        eps_flare: float = 0.20,
    ) -> None:
        self.core_means = np.atleast_2d(np.asarray(core_means, dtype=np.float64))
        self.k_core, self.dim = self.core_means.shape
        covs = np.asarray(core_covs, dtype=np.float64)
        if covs.ndim == 2:
            covs = covs[None, :, :]
        self.core_chols = np.array([np.linalg.cholesky(c) for c in covs], dtype=np.float64)
        if core_weights is None:
            cw = np.full(self.k_core, 1.0 / self.k_core, dtype=np.float64)
        else:
            cw = np.asarray(core_weights, dtype=np.float64)
            cw = cw / np.sum(cw)
        self.core_weights = cw
        self.eps_flare = float(eps_flare)
        self.flare_df = float(flare_df)

        if flare_mean is None:
            self.flare_mean = np.sum(cw[:, None] * self.core_means, axis=0)
        else:
            self.flare_mean = np.asarray(flare_mean, dtype=np.float64)

        if flare_cov is None:
            # Cover all core components plus broad power-law flare halo
            diff = self.core_means - self.flare_mean[None, :]
            spread = (cw[:, None] * diff).T @ diff
            avg_cov = np.tensordot(cw, covs, axes=([0], [0]))
            self.flare_cov = 2.0 * (spread + avg_cov) + 0.5 * np.eye(self.dim)
        else:
            self.flare_cov = np.asarray(flare_cov, dtype=np.float64)
        self.flare_chol = np.linalg.cholesky(self.flare_cov)

    def _stratified_counts(self, n: int) -> tuple[np.ndarray, int]:
        """Compute deterministic integer stratified counts (core_counts, n_flare) summing to n."""
        n_flare = int(round(n * self.eps_flare))
        n_core = n - n_flare
        counts = np.zeros(self.k_core, dtype=int)
        if n_core > 0:
            raw = self.core_weights * n_core
            counts = np.floor(raw).astype(int)
            rem = n_core - int(np.sum(counts))
            if rem > 0:
                order = np.argsort(-(raw - counts))
                counts[order[:rem]] += 1
        return counts, n_flare

    def sample(self, n: int, rng: np.random.Generator, stratified: bool = True) -> np.ndarray:
        """Draw n samples from q_def(x) (optionally stratified across core & flare)."""
        if stratified:
            counts, n_flare = self._stratified_counts(n)
        else:
            n_flare = int(rng.binomial(n, self.eps_flare))
            n_core = n - n_flare
            counts = rng.multinomial(n_core, self.core_weights) if n_core > 0 else np.zeros(self.k_core, dtype=int)

        parts = []
        for k in range(self.k_core):
            nk = int(counts[k])
            if nk > 0:
                z = rng.standard_normal((nk, self.dim)) @ self.core_chols[k].T
                parts.append(self.core_means[k][None, :] + z)

        if n_flare > 0:
            z = rng.standard_normal((n_flare, self.dim)) @ self.flare_chol.T
            chi = rng.chisquare(self.flare_df, size=(n_flare, 1))
            parts.append(self.flare_mean[None, :] + z / np.sqrt(chi / self.flare_df))

        return np.vstack(parts)

    def _log_pdf_with_weights(
        self, X: np.ndarray, comp_weights_core: np.ndarray, weight_flare: float
    ) -> np.ndarray:
        """Evaluate log(sum_k w_k q_core_k(x) + w_flare q_flare(x)) skipping zero-weight terms."""
        terms = []
        for k in range(self.k_core):
            wk = float(comp_weights_core[k])
            if wk > 0.0:
                terms.append(np.log(wk) + _mvn_logpdf_batch(X, self.core_means[k], self.core_chols[k]))
        if weight_flare > 0.0:
            terms.append(
                np.log(weight_flare)
                + _mvt_logpdf_batch(X, self.flare_mean, self.flare_chol, self.flare_df)
            )
        return logsumexp(np.stack(terms, axis=0), axis=0)

    def log_pdf(self, X: np.ndarray) -> np.ndarray:
        """Evaluate nominal log q_def(x) = log((1 - eps) q_core(x) + eps q_flare(x))."""
        return self._log_pdf_with_weights(
            X, (1.0 - self.eps_flare) * self.core_weights, self.eps_flare
        )

    def run(
        self,
        log_prob: Callable[[np.ndarray], float],
        n_samples: int = 4000,
        stratified: bool = True,
        seed: int = 0,
    ) -> FlareDefensiveISResult:
        rng = np.random.default_rng(seed)
        X = self.sample(n_samples, rng, stratified=stratified)
        if stratified:
            # Exact balance-heuristic denominator using REALIZED integer stratified counts n_k / n
            core_counts, n_flare = self._stratified_counts(n_samples)
            log_q = self._log_pdf_with_weights(
                X, core_counts.astype(np.float64) / n_samples, float(n_flare) / n_samples
            )
        else:
            log_q = self.log_pdf(X)
        log_pi = np.array([log_prob(X[i]) for i in range(n_samples)], dtype=np.float64)
        log_w = log_pi - log_q
        lse_w = float(logsumexp(log_w))
        log_z = lse_w - float(np.log(n_samples))
        w_norm = np.exp(log_w - lse_w)
        ess = float(1.0 / np.sum(w_norm * w_norm))
        mean = np.sum(w_norm[:, None] * X, axis=0)
        var = np.sum(w_norm[:, None] * ((X - mean[None, :]) ** 2), axis=0)
        return FlareDefensiveISResult(
            samples=X,
            log_weights=log_w,
            weights=w_norm,
            log_z=log_z,
            mean=mean,
            var=var,
            ess=ess,
            max_weight=float(np.max(w_norm)),
            flare_fraction=self.eps_flare,
        )


# ---------------------------------------------------------------------------
# (b) Control-Variate Poissonian Photon Shot-Noise Likelihood & Pseudo-Marginal MH
# ---------------------------------------------------------------------------


_LOGISTIC_THIRD_DERIV_BOUND = 1.0 / (6.0 * np.sqrt(3.0))  # exact sup |phi'''(z)|
_LOGISTIC_TAYLOR_CONST = _LOGISTIC_THIRD_DERIV_BOUND / 6.0  # 1 / (36 * sqrt(3))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def _log_logistic_loss(z: np.ndarray) -> np.ndarray:
    """Compute log(1 + exp(z)) stably."""
    return np.logaddexp(0.0, z)


class LogisticPlatePoissonLikelihood:
    """Exact nonnegative unbiased Poisson photon estimator for N-plate Bayesian logistic regression.

    Model:
        theta ~ N(0, prior_std^2 I_d)
        y_i | x_i, theta ~ Bernoulli(sigmoid(x_i^T theta)),   i = 1..N

    Control variate around MAP theta*:
        l_hat_i(theta) = l_i(theta*) + g_i^T delta + 0.5 * delta^T H_i delta
        S_cv(theta)    = sum_i l_hat_i(theta)   [evaluated in O(d^2), independent of N!]

    Exact Lagrange remainder bound (valid for ALL i and ALL theta):
        |r_i(theta)| = |l_i(theta) - l_hat_i(theta)| <= (1 / (36*sqrt(3))) * (R_max * ||delta||)^3 =: M(theta)

    Setting Delta_i(theta) = r_i(theta) + M(theta) >= 0 and drawing K ~ Poisson(lambda):
        L_hat(theta) = exp(S_cv(theta) - N*M(theta) + lambda) * prod_{j=1}^K (N / lambda * Delta_{I_j}(theta))
    satisfies:
        1. L_hat(theta) >= 0 ALWAYS (strictly nonnegative).
        2. E[L_hat(theta) | theta] == exp(sum_{i=1}^N l_i(theta)) == L(theta) EXACTLY!
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        prior_std: float = 2.5,
        max_lambda: float = 30.0,
        min_lambda: float = 0.25,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.n_obs, self.dim = self.X.shape
        self.prior_std = float(prior_std)
        self.max_lambda = float(max_lambda)
        self.min_lambda = float(min_lambda)

        # Find MAP theta* to anchor the second-order control variate
        res = minimize(
            lambda th: -self.exact_log_posterior(th),
            np.zeros(self.dim, dtype=np.float64),
            jac=lambda th: -self.exact_grad_log_posterior(th),
            method="BFGS",
        )
        self.theta_star = res.x.copy()

        # Precompute O(1)-in-N control-variate sufficient statistics at theta*
        z_star = self.X @ self.theta_star
        p_star = _sigmoid(z_star)
        self._l_star_i = self.y * z_star - _log_logistic_loss(z_star)
        self._g_star_i = (self.y - p_star)[:, None] * self.X  # (N, d)
        self._w_star_i = p_star * (1.0 - p_star)  # (N,)

        self.s0_cv = float(np.sum(self._l_star_i))
        self.g_cv = np.sum(self._g_star_i, axis=0)  # (d,)
        # H_tot = - X^T diag(w_star) X
        self.H_cv = -(self.X.T * self._w_star_i[None, :]) @ self.X  # (d, d)

        # Exact Laplace posterior covariance for proposal preconditioning
        neg_hess_post = -self.H_cv + (1.0 / (self.prior_std**2)) * np.eye(self.dim)
        self.laplace_cov = np.linalg.inv(neg_hess_post)
        self.laplace_chol = np.linalg.cholesky(self.laplace_cov)

        # Per-datum importance weights p_i proportional to ||x_i||^3 for exact
        # tight importance-thinned Taylor bounds (avoids worst-case R_max^3 blowup!)
        r_i = np.linalg.norm(self.X, axis=1)
        self._r3_i = np.maximum(r_i**3, 1e-12)
        self._sum_r3 = float(np.sum(self._r3_i))
        self._thin_probs = self._r3_i / self._sum_r3
        self._thin_cdf = np.cumsum(self._thin_probs)
        self._thin_cdf[-1] = 1.0
        self.r_max = float(np.max(r_i))

    def log_prior(self, theta: np.ndarray) -> float:
        return -0.5 * float(np.dot(theta, theta)) / (self.prior_std**2)

    def exact_log_likelihood(self, theta: np.ndarray) -> float:
        z = self.X @ theta
        return float(np.sum(self.y * z - _log_logistic_loss(z)))

    def exact_log_posterior(self, theta: np.ndarray) -> float:
        return self.log_prior(theta) + self.exact_log_likelihood(theta)

    def exact_grad_log_posterior(self, theta: np.ndarray) -> np.ndarray:
        z = self.X @ theta
        p = _sigmoid(z)
        grad_lik = self.X.T @ (self.y - p)
        return grad_lik - theta / (self.prior_std**2)

    def control_variate_sum(self, theta: np.ndarray) -> float:
        delta = theta - self.theta_star
        return (
            self.s0_cv
            + float(np.dot(self.g_cv, delta))
            + 0.5 * float(delta @ self.H_cv @ delta)
        )

    def total_residual_bound(self, theta: np.ndarray) -> float:
        """Exact deterministic sum bound B(theta) = sum_i m_i(theta) >= sum_i |r_i(theta)|."""
        delta_norm = float(np.linalg.norm(theta - self.theta_star))
        return float(_LOGISTIC_TAYLOR_CONST * self._sum_r3 * (delta_norm**3))

    def _datum_residual(self, idx: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Evaluate exact r_i(theta) = l_i(theta) - l_hat_i(theta) ONLY at indices idx."""
        delta = theta - self.theta_star
        Xi = self.X[idx]
        yi = self.y[idx]
        zi = Xi @ theta
        li = yi * zi - _log_logistic_loss(zi)
        xd = Xi @ delta
        l_hat_i = (
            self._l_star_i[idx]
            + self._g_star_i[idx] @ delta
            - 0.5 * self._w_star_i[idx] * (xd * xd)
        )
        return li - l_hat_i

    def estimate_log_likelihood(
        self,
        theta: np.ndarray,
        rng: np.random.Generator,
        force_poisson: bool = False,
    ) -> tuple[float, int]:
        """Draw strictly nonnegative unbiased importance-thinned Poisson photon estimate.

        Uses per-datum exact bound m_i(theta) = c * ||x_i||^3 * ||delta||^3 with
        photon thinning distribution p_i = ||x_i||^3 / sum_j ||x_j||^3 so that:
            Delta_i(theta) = r_i(theta) + m_i(theta) >= 0  for every i,
            E[Delta_I / p_I] = sum_i r_i(theta) + B(theta),  B(theta) = sum_i m_i(theta).
        Returns (log L_hat(theta), n_data_evals) with E[L_hat(theta)] == L(theta) EXACTLY.
        """
        b_tot = self.total_residual_bound(theta)

        # Deterministic fallback to exact likelihood far in the tail (preserves exact unbiasedness!)
        if not force_poisson and b_tot > self.max_lambda:
            return self.exact_log_likelihood(theta), self.n_obs

        lam = max(b_tot, self.min_lambda)
        s_cv = self.control_variate_sum(theta)
        k = int(rng.poisson(lam))
        if k == 0:
            return float(s_cv - b_tot + lam), 0

        # O(k log N) importance-thinned index sampling from p_i = ||x_i||^3 / sum_j ||x_j||^3
        u = rng.uniform(0.0, 1.0, size=k)
        idx = np.searchsorted(self._thin_cdf, u, side="right")
        idx = np.minimum(idx, self.n_obs - 1)

        r_i = self._datum_residual(idx, theta)
        delta_norm = float(np.linalg.norm(theta - self.theta_star))
        m_i = _LOGISTIC_TAYLOR_CONST * self._r3_i[idx] * (delta_norm**3)
        raw_delta = r_i + m_i
        if np.any(raw_delta < -1e-10):
            raise AssertionError(
                f"Taylor remainder bound violated: min(r_i + m_i) = {float(np.min(raw_delta)):.3e}"
            )
        delta_i = np.maximum(raw_delta, 0.0)
        if np.any(delta_i <= 0.0):
            return -np.inf, k

        # Importance-weighted factor: Delta_i / (lambda * p_i)
        log_prod = float(np.sum(np.log(delta_i / (lam * self._thin_probs[idx]))))
        return float(s_cv - b_tot + lam + log_prod), k


def make_synthetic_logistic_plate(
    n_obs: int = 500, dim: int = 2, seed: int = 123
) -> tuple[LogisticPlatePoissonLikelihood, np.ndarray]:
    """Generate a synthetic N=500 logistic regression plate target."""
    rng = np.random.default_rng(seed)
    X_raw = rng.normal(0.0, 1.0, size=(n_obs, dim))
    # Mild correlation across covariates and clip extreme outliers for realistic bounded design
    X = np.clip(X_raw, -2.5, 2.5)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    beta_true = np.linspace(0.7, -0.5, dim)
    probs = _sigmoid(X @ beta_true)
    y = rng.binomial(1, probs).astype(np.float64)
    return LogisticPlatePoissonLikelihood(X, y, prior_std=2.5), beta_true


@dataclass
class PseudoMarginalResult:
    samples: np.ndarray
    accept_rate: float
    mean_data_evals_per_step: float
    total_data_evals: int
    data_savings_factor: float


def run_pseudo_marginal_photon_mcmc(
    model: LogisticPlatePoissonLikelihood,
    n_samples: int = 3000,
    n_warmup: int = 500,
    proposal_scale: float | None = None,
    seed: int = 0,
) -> PseudoMarginalResult:
    """Strictly T2 exact Pseudo-Marginal MH using Control-Variate Poissonian Photon Estimator."""
    rng = np.random.default_rng(seed)
    dim = model.dim
    if proposal_scale is None:
        proposal_scale = 2.38 / np.sqrt(dim)

    theta = model.theta_star.copy()
    log_l_hat, n_ev = model.estimate_log_likelihood(theta, rng)
    while not np.isfinite(log_l_hat):
        log_l_hat, ev2 = model.estimate_log_likelihood(theta, rng)
        n_ev += ev2
    log_p_curr = model.log_prior(theta) + log_l_hat

    total_iters = n_warmup + n_samples
    samples = np.empty((n_samples, dim), dtype=np.float64)
    accepted = 0
    total_evals = n_ev

    for it in range(total_iters):
        prop = theta + proposal_scale * (model.laplace_chol @ rng.standard_normal(dim))
        log_l_prop, k_ev = model.estimate_log_likelihood(prop, rng)
        total_evals += k_ev
        if np.isfinite(log_l_prop):
            log_p_prop = model.log_prior(prop) + log_l_prop
            log_acc = log_p_prop - log_p_curr
            if np.log(rng.uniform()) < min(0.0, log_acc):
                theta = prop
                log_p_curr = log_p_prop
                if it >= n_warmup:
                    accepted += 1
        if it >= n_warmup:
            samples[it - n_warmup] = theta

    mean_ev = total_evals / total_iters
    return PseudoMarginalResult(
        samples=samples,
        accept_rate=accepted / max(n_samples, 1),
        mean_data_evals_per_step=mean_ev,
        total_data_evals=total_evals,
        data_savings_factor=model.n_obs / max(mean_ev, 1e-12),
    )


def run_exact_full_data_mh(
    model: LogisticPlatePoissonLikelihood,
    n_samples: int = 5000,
    n_warmup: int = 500,
    seed: int = 999,
) -> np.ndarray:
    """Exact full-data MH reference for benchmarking the pseudo-marginal posterior."""
    rng = np.random.default_rng(seed)
    dim = model.dim
    scale = 2.38 / np.sqrt(dim)
    theta = model.theta_star.copy()
    lp = model.exact_log_posterior(theta)
    out = np.empty((n_samples, dim), dtype=np.float64)
    for it in range(n_warmup + n_samples):
        prop = theta + scale * (model.laplace_chol @ rng.standard_normal(dim))
        lp_prop = model.exact_log_posterior(prop)
        if np.log(rng.uniform()) < min(0.0, lp_prop - lp):
            theta, lp = prop, lp_prop
        if it >= n_warmup:
            out[it - n_warmup] = theta
    return out


# ---------------------------------------------------------------------------
# (c) Local Image Log-Slope (ILS * sqrt(N_eff)) Line-Edge Roughness (LER) Map
# ---------------------------------------------------------------------------


@dataclass
class LERDiagnosticMap:
    grid_x: np.ndarray
    grid_y: np.ndarray
    log_density: np.ndarray
    ils: np.ndarray  # Image Log-Slope ||grad log pi(x)||
    local_neff: np.ndarray  # Local effective photon count n_eff(x)
    ler: np.ndarray  # Predicted 1-sigma positional LER ~ 1 / (ILS * sqrt(n_eff))
    global_neff: float


def compute_ler_diagnostic(
    target: Target2D,
    samples: np.ndarray,
    weights: np.ndarray | None = None,
    bounds: tuple[float, float, float, float] = (-4.5, 4.5, -4.5, 4.5),
    grid_size: int = 41,
    bandwidth: float | None = None,
) -> LERDiagnosticMap:
    """Compute EUV Image Log-Slope (ILS) and Line-Edge Roughness (LER) map on a 2D grid.

    In EUV lithography, positional contour uncertainty perpendicular to an
    iso-density contour scales as:
        LER(x) = 1 / (ILS(x) * sqrt(n_eff(x))),
    where ILS(x) = ||grad log pi(x)|| is the local Image Log-Slope and
    n_eff(x) = N_eff * hat_p_kde(x) * (2*pi*h^2) is the local effective photon count
    within a resolution element of bandwidth h.
    """
    n = samples.shape[0]
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)

    global_neff = float(1.0 / np.sum(w * w))
    if bandwidth is None:
        std = np.sqrt(np.sum(w[:, None] * (samples - np.sum(w[:, None] * samples, axis=0)) ** 2, axis=0))
        bandwidth = float(np.mean(std) * (global_neff ** (-1.0 / 6.0)))
        bandwidth = max(bandwidth, 0.15)

    gx = np.linspace(bounds[0], bounds[1], grid_size)
    gy = np.linspace(bounds[2], bounds[3], grid_size)
    XX, YY = np.meshgrid(gx, gy, indexing="ij")
    pts = np.column_stack([XX.ravel(), YY.ravel()])

    log_dens = np.array([target.log_prob(p) for p in pts], dtype=np.float64)
    ils = np.array([float(np.linalg.norm(target.grad_log_prob(p))) for p in pts], dtype=np.float64)

    # Local effective photon count inside Gaussian resolution kernel exp(-||x - x_i||^2 / (2 h^2))
    # n_eff(x) = N_eff * sum_i w_i * exp(-||x - x_i||^2 / (2 h^2))
    inv_2h2 = 0.5 / (bandwidth * bandwidth)
    local_neff = np.empty(pts.shape[0], dtype=np.float64)
    # Chunked evaluation to keep memory small
    chunk = 256
    for start in range(0, pts.shape[0], chunk):
        sub = pts[start : start + chunk]
        d2 = (
            np.sum(sub * sub, axis=1, keepdims=True)
            + np.sum(samples * samples, axis=1)[None, :]
            - 2.0 * (sub @ samples.T)
        )
        kern = np.exp(-np.maximum(d2, 0.0) * inv_2h2)
        local_neff[start : start + chunk] = global_neff * (kern @ w)

    # LER = 1 / (ILS * sqrt(n_eff)), safely floored where ILS or n_eff vanishes
    ler = 1.0 / (np.maximum(ils, 1e-6) * np.sqrt(np.maximum(local_neff, 1e-6)))

    shape = (grid_size, grid_size)
    return LERDiagnosticMap(
        grid_x=gx,
        grid_y=gy,
        log_density=log_dens.reshape(shape),
        ils=ils.reshape(shape),
        local_neff=local_neff.reshape(shape),
        ler=ler.reshape(shape),
        global_neff=global_neff,
    )


def empirical_contour_ler_at_points(
    target: Target2D,
    contour_points: np.ndarray,
    sample_batches: list[np.ndarray],
    bandwidth: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure empirical positional LER normal to iso-density contours vs theoretical 1/(ILS*sqrt(N_eff)).

    For each reference point x0 on a target contour log pi(x0) = c, estimates the
    KDE log-density level across B independent sample clouds along the local normal
    n(x0) = grad log pi(x0) / ||grad log pi(x0)||. By first-order contour perturbation:
        delta_s_perp ≈ (log p_hat_b(x0) - mean_b log p_hat_b(x0)) / ILS(x0),
    or equivalently the zero-crossing displacement s_b where log p_hat_b(x0 + s_b * n) = target_level.
    We compute direct normal-ray zero-crossing displacements s_b across all B batches
    and return (empirical_std_s, predicted_ler_proxy = 1 / (ILS * sqrt(N_eff_local))).
    """
    contour_points = np.asarray(contour_points, dtype=np.float64)
    m = contour_points.shape[0]
    n_batches = len(sample_batches)
    inv_2h2 = 0.5 / (bandwidth * bandwidth)

    emp_std = np.empty(m, dtype=np.float64)
    pred_ler = np.empty(m, dtype=np.float64)

    for idx in range(m):
        x0 = contour_points[idx]
        g = target.grad_log_prob(x0)
        ils = float(np.linalg.norm(g))
        normal = g / max(ils, 1e-12)

        # Evaluate KDE along a short normal ray s in [-0.5, 0.5] for each batch
        # and find the iso-contour crossing relative to the batch-mean level at s=0
        s_grid = np.linspace(-0.45, 0.45, 45)
        ray_pts = x0[None, :] + s_grid[:, None] * normal[None, :]

        log_kdes = np.empty((n_batches, len(s_grid)), dtype=np.float64)
        local_counts = np.empty(n_batches, dtype=np.float64)
        for b, samp in enumerate(sample_batches):
            d2 = (
                np.sum(ray_pts * ray_pts, axis=1, keepdims=True)
                + np.sum(samp * samp, axis=1)[None, :]
                - 2.0 * (ray_pts @ samp.T)
            )
            k_mat = np.exp(-np.maximum(d2, 0.0) * inv_2h2)
            dens = np.mean(k_mat, axis=1) + 1e-30
            log_kdes[b] = np.log(dens)
            # Local effective count at x0 (middle index of s_grid)
            local_counts[b] = float(np.sum(k_mat[len(s_grid) // 2]))

        # Reference level = mean log KDE at s=0 across batches
        mid = len(s_grid) // 2
        ref_level = float(np.mean(log_kdes[:, mid]))
        # Local empirical slope along normal ray (accounts for finite KDE bandwidth smoothing)
        mean_curve = np.mean(log_kdes, axis=0)
        kde_slope = float((mean_curve[mid + 1] - mean_curve[mid - 1]) / (s_grid[mid + 1] - s_grid[mid - 1]))
        # Direct crossing displacement: solve log_kdes[b](s) = ref_level by linear interpolation
        displacements = []
        for b in range(n_batches):
            curve = log_kdes[b] - ref_level
            # Find crossing closest to mid
            if abs(kde_slope) > 1e-8:
                # Exact local root or secant displacement around s=0
                sign_changes = np.where(np.diff(np.sign(curve)) != 0)[0]
                if len(sign_changes) > 0:
                    j = sign_changes[np.argmin(np.abs(sign_changes - mid))]
                    t = -curve[j] / (curve[j + 1] - curve[j] + 1e-30)
                    s_cross = s_grid[j] + t * (s_grid[j + 1] - s_grid[j])
                else:
                    s_cross = -curve[mid] / kde_slope
                displacements.append(float(s_cross))
        emp_std[idx] = float(np.std(displacements))
        pred_ler[idx] = 1.0 / (max(ils, 1e-6) * np.sqrt(max(float(np.mean(local_counts)), 1e-6)))

    return emp_std, pred_ler
