"""Attenuated Phase-Shift Mask (Att-PSM) Complex-Amplitude Mixture Importance Sampling.

Exactness tier: T2 (strictly IS/IMH-exact, zero sign problem).

Wild DNA gene:
    Optical lithography Attenuated Phase-Shift Masks (Att-PSM) coat dark regions with a
    partially transmissive (6-18%) MoSi film imparting a pi phase shift relative to clear
    apertures. Destructive interference carves razor-sharp dark troughs between neighboring
    bright features and inside concave cavities, while the squared optical intensity
    |A(x)|^2 >= 0 remains strictly nonnegative and the attenuated background transmission
    prevents exact zero-intensity nodal blowup in importance weights.

Mathematical summary:
    Complex Gaussian wave amplitude in R^d:
        A(x) = sum_{k=1}^K c_k * exp(i * phi_k) * sqrt(g_k(x)),   g_k(x) = N(x | mu_k, Sigma_k)
    Analytic Bhattacharyya Gram matrix normalizer:
        G_{jk} = int sqrt(g_j(x) g_k(x)) dx
               = |Sigma_j|^{1/4} |Sigma_k|^{1/4} |Sigma_{jk}|^{-1/2}
                 * exp(-1/8 (mu_j - mu_k)^T Sigma_{jk}^{-1} (mu_j - mu_k)),
        Sigma_{jk} = (Sigma_j + Sigma_k) / 2,
        Z_A = int |A(x)|^2 dx = sum_{j,k} c_j c_k cos(phi_j - phi_k) G_{jk}.
    Defensive attenuated proposal (strictly positive everywhere):
        q(x) = (1 - eps) * |A(x)|^2 / Z_A + eps * q_0(x),   eps in (0, 1).
    Exact sampling from |A(x)|^2 / Z_A uses rejection sampling from the tight
    Cauchy-Schwarz majorant:
        |A(x)|^2 <= (sum_k c_k) * (sum_k c_k g_k(x)) <= K * sum_k c_k^2 g_k(x).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import linalg, optimize, special


# ---------------------------------------------------------------------------
# Standard self-contained Atlas & d >= 6 benchmark targets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkTarget:
    """Self-contained benchmark target for importance sampling and IMH evaluation."""

    name: str
    dim: int
    log_prob: Callable[[np.ndarray], np.ndarray]
    log_z: float
    exact_sample: Callable[[int, np.random.Generator], np.ndarray] | None = None
    true_mean: np.ndarray | None = None
    true_var: np.ndarray | None = None


def make_four_modes(dim: int = 2, sep: float = 2.0, sigma: float = 0.65) -> BenchmarkTarget:
    """Four-mode Gaussian mixture in R^dim (corners on first 2 coords, narrow saddles)."""
    centers = np.zeros((4, dim), dtype=np.float64)
    centers[:, :2] = np.array(
        [[-sep, -sep], [-sep, sep], [sep, -sep], [sep, sep]], dtype=np.float64
    )
    weights = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    log_w = np.log(weights)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi * sigma**2)
    inv_var = 1.0 / (sigma**2)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diff = x[:, None, :] - centers[None, :, :]
        comp = -0.5 * inv_var * np.sum(diff**2, axis=-1) + log_norm + log_w[None, :]
        return special.logsumexp(comp, axis=-1)

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(4, size=n, p=weights)
        return centers[idx] + rng.normal(0.0, sigma, size=(n, dim))

    true_mean = np.zeros(dim, dtype=np.float64)
    true_var = np.full(dim, sigma**2, dtype=np.float64)
    true_var[:2] += sep**2
    return BenchmarkTarget(
        name=f"four_modes_{dim}d",
        dim=dim,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=true_mean,
        true_var=true_var,
    )


def make_banana_2d(b: float = 0.25, sigma_x: float = 2.0, sigma_y: float = 0.35) -> BenchmarkTarget:
    """Concave 2D Banana (Rosenbrock-type warped Gaussian) with exact log Z = 0."""
    log_norm = -np.log(2.0 * np.pi * sigma_x * sigma_y)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        x1 = x[:, 0]
        x2 = x[:, 1]
        y = x2 - b * (x1**2 - sigma_x**2)
        return log_norm - 0.5 * (x1 / sigma_x) ** 2 - 0.5 * (y / sigma_y) ** 2

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        x1 = rng.normal(0.0, sigma_x, size=n)
        x2 = b * (x1**2 - sigma_x**2) + rng.normal(0.0, sigma_y, size=n)
        return np.column_stack([x1, x2])

    # E[x1] = 0, Var(x1) = sigma_x^2
    # E[x2] = 0, Var(x2) = 2 * b^2 * sigma_x^4 + sigma_y^2
    true_mean = np.array([0.0, 0.0], dtype=np.float64)
    true_var = np.array([sigma_x**2, 2.0 * (b**2) * (sigma_x**4) + sigma_y**2], dtype=np.float64)
    return BenchmarkTarget(
        name="banana_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=true_mean,
        true_var=true_var,
    )


def make_ring_2d(radius: float = 3.0, width: float = 0.35) -> BenchmarkTarget:
    """2D Annular Ring target with empty concave interior and analytic normalizer."""
    # Integral int_0^infty 2*pi*r * exp(-0.5*((r - R)/w)^2) dr
    # Using exact Gaussian moment over r >= 0:
    z0 = radius / width
    phi_z0 = special.ndtr(z0)
    pdf_z0 = np.exp(-0.5 * z0**2) / np.sqrt(2.0 * np.pi)
    integral = 2.0 * np.pi * (
        radius * width * np.sqrt(2.0 * np.pi) * phi_z0 + (width**2) * np.sqrt(2.0 * np.pi) * pdf_z0
    )
    log_norm = -np.log(integral)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        r = np.linalg.norm(x, axis=-1)
        return log_norm - 0.5 * ((r - radius) / width) ** 2

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        # Exact rejection sampling for p(r) propto r * exp(-0.5*((r-R)/w)^2) on r > 0
        out_r = []
        r_peak = 0.5 * (radius + np.sqrt(radius**2 + 4.0 * width**2))
        M_const = (r_peak / radius) * np.exp(-0.5 * ((r_peak - radius) / width) ** 2) * 1.05
        # Simpler: draw from proposal r ~ N(R, w^2) truncated to r > 0 with r/r_max accept
        # Better: inverse CDF on fine grid or exact mixture of Gaussian + Rayleigh.
        # Exact decomposition: r = R + (r - R). Use exact rejection with shifted Gaussian envelope
        # r * exp(-0.5*(r-R)^2/w^2) <= C * exp(-0.5*(r-r_peak)^2/(1.2*w)^2)
        env_sig = 1.25 * width
        # Evaluate max ratio numerically on [0, R + 8w]
        grid = np.linspace(0.0, radius + 8.0 * width, 4000)
        log_f = np.log(np.maximum(grid, 1e-300)) - 0.5 * ((grid - radius) / width) ** 2
        log_g = -0.5 * ((grid - r_peak) / env_sig) ** 2
        log_M = float(np.max(log_f - log_g)) + 1e-6
        count = 0
        while count < n:
            batch = max(2 * (n - count), 128)
            cand = rng.normal(r_peak, env_sig, size=batch)
            pos = cand > 0.0
            cand = cand[pos]
            if cand.size == 0:
                continue
            lf = np.log(cand) - 0.5 * ((cand - radius) / width) ** 2
            lg = -0.5 * ((cand - r_peak) / env_sig) ** 2
            u = rng.uniform(size=cand.size)
            acc = cand[np.log(u) < (lf - lg - log_M)]
            out_r.append(acc)
            count += acc.size
        r_draws = np.concatenate(out_r)[:n]
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
        return np.column_stack([r_draws * np.cos(theta), r_draws * np.sin(theta)])

    # Var(x1) = Var(x2) = 0.5 * E[r^2]
    # Compute E[r^2] numerically to 1e-13 on [0, R + 12w]
    grid = np.linspace(0.0, radius + 12.0 * width, 10000)
    dr = grid[1] - grid[0]
    dens = np.exp(log_norm - 0.5 * ((grid - radius) / width) ** 2) * 2.0 * np.pi * grid
    er2 = float(np.sum((grid**2) * dens) * dr)
    return BenchmarkTarget(
        name="ring_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.array([0.0, 0.0], dtype=np.float64),
        true_var=np.array([0.5 * er2, 0.5 * er2], dtype=np.float64),
    )


def make_neals_funnel(dim: int = 2, sigma_v: float = 1.8) -> BenchmarkTarget:
    """Neal's Funnel in R^dim: v ~ N(0, sigma_v^2), x_j | v ~ N(0, exp(v))."""
    log_2pi = np.log(2.0 * np.pi)
    log_sv = np.log(sigma_v)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        v = x[:, 0]
        rest = x[:, 1:]
        lp_v = -0.5 * (v / sigma_v) ** 2 - log_sv - 0.5 * log_2pi
        lp_rest = np.sum(-0.5 * (rest**2) * np.exp(-v[:, None]) - 0.5 * v[:, None] - 0.5 * log_2pi, axis=-1)
        return lp_v + lp_rest

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        v = rng.normal(0.0, sigma_v, size=(n, 1))
        rest = np.exp(0.5 * v) * rng.normal(0.0, 1.0, size=(n, dim - 1))
        return np.concatenate([v, rest], axis=-1)

    true_mean = np.zeros(dim, dtype=np.float64)
    true_var = np.empty(dim, dtype=np.float64)
    true_var[0] = sigma_v**2
    true_var[1:] = np.exp(0.5 * sigma_v**2)
    return BenchmarkTarget(
        name=f"neals_funnel_{dim}d",
        dim=dim,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=true_mean,
        true_var=true_var,
    )


# ---------------------------------------------------------------------------
# Multivariate Student-t defensive component q_0(x)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DefensiveStudentT:
    """Heavy-tailed multivariate Student-t defensive floor q_0(x) > 0 everywhere."""

    mean: np.ndarray  # (d,)
    cov: np.ndarray  # (d, d) scale matrix
    df: float = 4.0

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64)
        cov = np.asarray(self.cov, dtype=np.float64)
        d = mean.shape[0]
        if cov.shape != (d, d):
            raise ValueError(f"Expected cov shape {(d, d)}, got {cov.shape}")
        chol = linalg.cholesky(cov, lower=True)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        log_norm = (
            float(special.gammaln(0.5 * (self.df + d)))
            - float(special.gammaln(0.5 * self.df))
            - 0.5 * d * np.log(self.df * np.pi)
            - 0.5 * logdet
        )
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "cov", cov)
        object.__setattr__(self, "_chol", chol)
        object.__setattr__(self, "_log_norm", log_norm)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d = self.mean.shape[0]
        diff = (x - self.mean[None, :]).T  # (d, n)
        sol = linalg.solve_triangular(self._chol, diff, lower=True)
        quad = np.sum(sol**2, axis=0)
        return self._log_norm - 0.5 * (self.df + d) * np.log1p(quad / self.df)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        d = self.mean.shape[0]
        z = rng.standard_normal(size=(n, d)) @ self._chol.T
        chi2 = rng.chisquare(self.df, size=(n, 1))
        return self.mean[None, :] + z / np.sqrt(chi2 / self.df)


# ---------------------------------------------------------------------------
# Analytic Bhattacharyya Gram Matrix & Complex-Amplitude Att-PSM Proposal
# ---------------------------------------------------------------------------


def bhattacharyya_gram(means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Compute exact Gram matrix G_{jk} = int sqrt(g_j(x) g_k(x)) dx in R^d.

    For Gaussian densities g_j = N(mu_j, Sigma_j) and g_k = N(mu_k, Sigma_k):
        Sigma_{jk} = (Sigma_j + Sigma_k) / 2
        G_{jk} = exp( 1/4 log|Sigma_j| + 1/4 log|Sigma_k| - 1/2 log|Sigma_{jk}|
                      - 1/8 (mu_j - mu_k)^T Sigma_{jk}^{-1} (mu_j - mu_k) ).
    """
    means = np.asarray(means, dtype=np.float64)
    covs = np.asarray(covs, dtype=np.float64)
    K, d = means.shape
    logdets = np.empty(K, dtype=np.float64)
    for k in range(K):
        L = linalg.cholesky(covs[k], lower=True)
        logdets[k] = 2.0 * float(np.sum(np.log(np.diag(L))))

    G = np.eye(K, dtype=np.float64)
    for j in range(K):
        for k in range(j + 1, K):
            sig_jk = 0.5 * (covs[j] + covs[k])
            L_jk = linalg.cholesky(sig_jk, lower=True)
            logdet_jk = 2.0 * float(np.sum(np.log(np.diag(L_jk))))
            diff = means[j] - means[k]
            sol = linalg.solve_triangular(L_jk, diff, lower=True)
            quad = float(np.dot(sol, sol))
            log_g = 0.25 * (logdets[j] + logdets[k]) - 0.5 * logdet_jk - 0.125 * quad
            val = float(np.exp(log_g))
            G[j, k] = val
            G[k, j] = val
    return G


class AttPSMMixture:
    """Attenuated Phase-Shift Mask complex-amplitude Gaussian mixture proposal.

    Density:
        q(x) = (1 - eps) * |A(x)|^2 / Z_A + eps * q_0(x)
    where
        A(x) = sum_{k=1}^K c_k exp(i phi_k) sqrt(N(x | mu_k, Sigma_k))
        Z_A  = sum_{j,k} c_j c_k cos(phi_j - phi_k) G_{jk}.
    """

    def __init__(
        self,
        means: np.ndarray,
        covs: np.ndarray,
        amplitudes: np.ndarray,
        phases: np.ndarray,
        defensive: DefensiveStudentT | None = None,
        eps: float = 0.05,
    ) -> None:
        self.means = np.asarray(means, dtype=np.float64)
        self.covs = np.asarray(covs, dtype=np.float64)
        self.amplitudes = np.asarray(amplitudes, dtype=np.float64)
        self.phases = np.asarray(phases, dtype=np.float64)
        self.eps = float(eps)

        K, d = self.means.shape
        if self.covs.shape != (K, d, d):
            raise ValueError(f"Expected covs shape {(K, d, d)}, got {self.covs.shape}")
        if self.amplitudes.shape != (K,) or self.phases.shape != (K,):
            raise ValueError("amplitudes and phases must have shape (K,)")
        if np.any(self.amplitudes < 0.0):
            raise ValueError("amplitudes c_k must be >= 0 (encode sign in phases phi_k)")
        if not (0.0 <= self.eps < 1.0):
            raise ValueError("eps must be in [0, 1)")

        self.K = K
        self.dim = d
        self._chols = np.empty((K, d, d), dtype=np.float64)
        self._log_norms = np.empty(K, dtype=np.float64)
        for k in range(K):
            L = linalg.cholesky(self.covs[k], lower=True)
            self._chols[k] = L
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            self._log_norms[k] = -0.5 * (d * np.log(2.0 * np.pi) + logdet)

        self.gram = bhattacharyya_gram(self.means, self.covs)
        phase_diff = self.phases[:, None] - self.phases[None, :]
        self.z_a = float(
            np.sum((self.amplitudes[:, None] * self.amplitudes[None, :]) * np.cos(phase_diff) * self.gram)
        )
        if self.z_a <= 1e-15:
            raise ValueError(f"Degenerate zero-norm wave amplitude: Z_A={self.z_a}")
        self.log_z_a = float(np.log(self.z_a))

        self._cos_phi = np.cos(self.phases)
        self._sin_phi = np.sin(self.phases)
        self._active = self.amplitudes > 0.0
        self._log_c = np.where(self._active, np.log(np.maximum(self.amplitudes, 1e-300)), -np.inf)

        if defensive is None:
            # Default broad Student-t defensive cover spanning all components
            mean0 = np.mean(self.means, axis=0)
            spread = np.cov(self.means.T) if K > 1 else np.zeros((d, d))
            spread = np.atleast_2d(spread)
            cov0 = 2.5 * (spread + np.mean(self.covs, axis=0)) + 0.5 * np.eye(d)
            defensive = DefensiveStudentT(mean=mean0, cov=cov0, df=4.0)
        self.defensive = defensive

    def _component_log_g(self, x: np.ndarray) -> np.ndarray:
        """Compute log g_k(x) for all k, returning shape (n, K)."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = x.shape[0]
        out = np.empty((n, self.K), dtype=np.float64)
        for k in range(self.K):
            diff = (x - self.means[k][None, :]).T  # (d, n)
            sol = linalg.solve_triangular(self._chols[k], diff, lower=True)
            out[:, k] = self._log_norms[k] - 0.5 * np.sum(sol**2, axis=0)
        return out

    def log_intensity(self, x: np.ndarray) -> np.ndarray:
        """Compute log(|A(x)|^2 / Z_A) stably in log-space (can be -inf at exact nodes)."""
        log_g = self._component_log_g(x)  # (n, K)
        # s_{ik} = log c_k + 0.5 * log g_k(x_i)
        s = self._log_c[None, :] + 0.5 * log_g
        m = np.max(s, axis=-1)  # (n,)
        scaled = np.exp(s - m[:, None])  # (n, K) in [0, 1]
        re = scaled @ self._cos_phi
        im = scaled @ self._sin_phi
        mag2 = re**2 + im**2
        with np.errstate(divide="ignore"):
            log_mag2 = np.where(mag2 > 0.0, np.log(mag2), -np.inf)
        return 2.0 * m + log_mag2 - self.log_z_a

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """Compute exact log q(x) = log((1 - eps) * |A(x)|^2 / Z_A + eps * q_0(x))."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        log_wave = self.log_intensity(x)
        if self.eps == 0.0:
            return log_wave
        log_q0 = self.defensive.log_prob(x)
        return np.logaddexp(np.log(1.0 - self.eps) + log_wave, np.log(self.eps) + log_q0)

    def _log_majorant(self, x: np.ndarray, tight: bool = True) -> np.ndarray:
        """Log of Cauchy-Schwarz majorant M(x) >= |A(x)|^2.

        Tight bound: M(x) = (sum_k c_k) * (sum_k c_k g_k(x)), integral = (sum_k c_k)^2.
        Loose bound: M(x) = K * sum_k c_k^2 g_k(x), integral = K * sum_k c_k^2.
        """
        log_g = self._component_log_g(x)
        if tight:
            sum_c = float(np.sum(self.amplitudes))
            return np.log(sum_c) + special.logsumexp(self._log_c[None, :] + log_g, axis=-1)
        return np.log(self.K) + special.logsumexp(2.0 * self._log_c[None, :] + log_g, axis=-1)

    @property
    def theoretical_rejection_rate(self) -> float:
        """Exact expected acceptance rate of tight Cauchy-Schwarz rejection sampler."""
        sum_c = float(np.sum(self.amplitudes))
        return self.z_a / (sum_c**2)

    def sample_wave(
        self, n: int, rng: np.random.Generator, tight_majorant: bool = True
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Draw exact i.i.d. samples from |A(x)|^2 / Z_A via Cauchy-Schwarz rejection sampling."""
        if tight_majorant:
            env_weights = self.amplitudes / np.sum(self.amplitudes)
            expected_rate = self.theoretical_rejection_rate
        else:
            c2 = self.amplitudes**2
            env_weights = c2 / np.sum(c2)
            expected_rate = self.z_a / (self.K * float(np.sum(c2)))

        accepted: list[np.ndarray] = []
        n_acc = 0
        n_prop = 0
        while n_acc < n:
            need = n - n_acc
            batch = int(np.clip(np.ceil(need / max(expected_rate, 0.02)) * 1.15, 64, 50000))
            comp_idx = rng.choice(self.K, size=batch, p=env_weights)
            z = rng.standard_normal(size=(batch, self.dim))
            # Draw x_i = mu_{k_i} + L_{k_i} z_i
            cand = self.means[comp_idx] + np.einsum("nij,nj->ni", self._chols[comp_idx], z)
            log_abs_a2 = self.log_intensity(cand) + self.log_z_a
            log_m = self._log_majorant(cand, tight=tight_majorant)
            log_ratio = log_abs_a2 - log_m
            # Guard tiny float rounding above 0
            if np.any(log_ratio > 1e-11):
                raise RuntimeError(f"Majorant violated: max log(|A|^2/M) = {np.max(log_ratio):.3e}")
            log_u = np.log(rng.uniform(size=batch))
            keep = log_u < log_ratio
            if np.any(keep):
                accepted.append(cand[keep])
                n_acc += int(np.sum(keep))
            n_prop += batch

        draws = np.vstack(accepted)[:n]
        stats = {
            "n_proposed": float(n_prop),
            "empirical_rej_rate": float(n_acc / max(n_prop, 1)),
            "theoretical_rej_rate": float(expected_rate),
        }
        return draws, stats

    def sample(
        self, n: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Draw exact i.i.d. samples from q(x) = (1 - eps) |A(x)|^2 / Z_A + eps q_0(x)."""
        n_def = int(rng.binomial(n, self.eps)) if self.eps > 0.0 else 0
        n_wave = n - n_def
        parts = []
        stats: dict[str, float] = {"n_defensive": float(n_def), "n_wave": float(n_wave)}
        if n_wave > 0:
            wave_draws, w_stats = self.sample_wave(n_wave, rng)
            parts.append(wave_draws)
            stats.update(w_stats)
        if n_def > 0:
            parts.append(self.defensive.sample(n_def, rng))
        draws = np.vstack(parts)
        rng.shuffle(draws)
        return draws, stats


# ---------------------------------------------------------------------------
# Phase Assignment (2-Coloring Conflict Graph) & Amplitude Fitting
# ---------------------------------------------------------------------------


def assign_2color_phases(means: np.ndarray, covs: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Assign binary phases phi_k in {0, pi} via Max-Cut 2-coloring of Bhattacharyya overlap graph.

    Maximizes sum_{j<k} G_{jk} * 1[phi_j != phi_k] so neighboring overlapping lobes are
    out of phase by pi and destructively carve the saddle between them.
    """
    G = bhattacharyya_gram(means, covs)
    K = G.shape[0]
    W = G.copy()
    np.fill_diagonal(W, 0.0)
    if threshold > 0.0:
        W[W < threshold] = 0.0

    # Spectral initialization using smallest eigenvector of normalized Laplacian / G
    # For Max-Cut of positive similarity W, maximize s^T (-W) s => smallest eigenvector of W
    eigvals, eigvecs = linalg.eigh(W)
    signs = np.where(eigvecs[:, 0] >= 0.0, 1.0, -1.0)
    if signs[0] < 0.0:
        signs = -signs

    # Exact greedy 1-flip local search to local Max-Cut optimum
    for _ in range(10 * K):
        improved = False
        for k in range(K):
            # Current contribution to sum_{j != k} W_{kj} * s_k * s_j (we want this minimal/negative)
            field = float(np.dot(W[k], signs))
            if signs[k] * field > 1e-14:
                signs[k] = -signs[k]
                improved = True
        if not improved:
            break
    if signs[0] < 0.0:
        signs = -signs
    return np.where(signs > 0.0, 0.0, np.pi)


def fit_signed_amplitudes(
    means: np.ndarray,
    covs: np.ndarray,
    probe_x: np.ndarray,
    probe_weights: np.ndarray,
    init_signed: np.ndarray | None = None,
    defensive: DefensiveStudentT | None = None,
    eps: float = 0.05,
    l2_reg: float = 1e-3,
    nonnegative: bool = False,
    maxiter: int = 120,
) -> AttPSMMixture:
    """Fit signed (phi in {0, pi}) or nonnegative (phi = 0) wave amplitudes via L-BFGS-B.

    Minimizes importance-weighted cross-entropy -sum_i w_i log q(x_i; a) + l2_reg * (sum |a_k|)^2 / Z_A
    where the regularizer keeps Cauchy-Schwarz rejection efficiency high.
    """
    means = np.asarray(means, dtype=np.float64)
    covs = np.asarray(covs, dtype=np.float64)
    probe_x = np.asarray(probe_x, dtype=np.float64)
    w = np.asarray(probe_weights, dtype=np.float64)
    w = w / np.sum(w)
    K, d = means.shape

    G = bhattacharyya_gram(means, covs)
    # Precompute log g_k(x_i)
    log_g = np.empty((probe_x.shape[0], K), dtype=np.float64)
    for k in range(K):
        L = linalg.cholesky(covs[k], lower=True)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        diff = (probe_x - means[k][None, :]).T
        sol = linalg.solve_triangular(L, diff, lower=True)
        log_g[:, k] = -0.5 * (d * np.log(2.0 * np.pi) + logdet + np.sum(sol**2, axis=0))

    # Scale per-sample sqrt(g_k(x_i)) relative to per-sample max for numerical stability
    half_lg = 0.5 * log_g
    row_shift = np.max(half_lg, axis=-1)
    psi = np.exp(half_lg - row_shift[:, None])  # (N, K)

    if defensive is None:
        mean0 = np.average(probe_x, axis=0, weights=w)
        diff0 = probe_x - mean0[None, :]
        cov0 = (diff0.T * w[None, :]) @ diff0
        cov0 = 2.5 * cov0 + 0.5 * np.eye(d)
        defensive = DefensiveStudentT(mean=mean0, cov=cov0, df=4.0)
    log_q0 = defensive.log_prob(probe_x)

    if init_signed is None:
        if nonnegative:
            a0 = np.ones(K, dtype=np.float64) / np.sqrt(K)
        else:
            phases0 = assign_2color_phases(means, covs)
            a0 = np.cos(phases0) / np.sqrt(K)
    else:
        a0 = np.asarray(init_signed, dtype=np.float64).copy()
        if nonnegative:
            a0 = np.abs(a0)

    log_1me = np.log(1.0 - eps)
    log_e = np.log(eps) if eps > 0.0 else -np.inf

    def obj_and_grad(a: np.ndarray) -> tuple[float, np.ndarray]:
        Ga = G @ a
        z_a = float(np.dot(a, Ga))
        if z_a <= 1e-12:
            return 1e6, np.zeros_like(a)
        log_z_a = np.log(z_a)
        amp = psi @ a  # (N,)
        amp2 = amp**2
        with np.errstate(divide="ignore"):
            log_wave = np.where(amp2 > 0.0, 2.0 * row_shift + np.log(amp2) - log_z_a, -np.inf)
        if eps > 0.0:
            log_q = np.logaddexp(log_1me + log_wave, log_e + log_q0)
            # Responsibility of wave component: r_i = (1-eps)*wave / q
            resp = np.exp(log_1me + log_wave - log_q)
        else:
            log_q = log_wave
            resp = np.ones_like(log_q)

        # Cross-entropy loss
        nll = -float(np.dot(w, log_q))

        # Smooth rejection-efficiency regularizer: l2_reg * (sum sqrt(a_k^2 + delta)) ^2 / Z_A
        delta = 1e-4
        abs_smooth = np.sqrt(a**2 + delta)
        l1_s = float(np.sum(abs_smooth))
        reg = l2_reg * (l1_s**2) / z_a

        # Gradient of nll w.r.t. a:
        # d/da log(|A|^2 / Z_A) = 2 * psi_i / amp_i - 2 * Ga / Z_A
        # Multiply by -w_i * resp_i, note resp_i / amp_i = resp_i * amp_i / amp2_i stays finite!
        safe_ratio = np.where(amp2 > 1e-300, resp * amp / np.maximum(amp2, 1e-300), 0.0)
        wr_sum = float(np.dot(w, resp))
        grad_nll = -2.0 * (psi.T @ (w * safe_ratio)) + 2.0 * wr_sum * (Ga / z_a)

        # Gradient of reg
        grad_l1 = a / abs_smooth
        grad_reg = l2_reg * (2.0 * l1_s * grad_l1 / z_a - 2.0 * (l1_s**2) * Ga / (z_a**2))
        return nll + reg, grad_nll + grad_reg

    bounds = [(0.0, None)] * K if nonnegative else None
    res = optimize.minimize(
        obj_and_grad,
        a0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-11},
    )
    a_opt = res.x
    # Normalize scale so Z_A = 1 (purely aesthetic, invariant for |A|^2 / Z_A)
    z_opt = float(a_opt @ G @ a_opt)
    if z_opt > 0.0:
        a_opt = a_opt / np.sqrt(z_opt)

    c_opt = np.abs(a_opt)
    phi_opt = np.where(a_opt >= 0.0, 0.0, np.pi)
    return AttPSMMixture(
        means=means,
        covs=covs,
        amplitudes=c_opt,
        phases=phi_opt,
        defensive=defensive,
        eps=eps,
    )


def build_gmm_baseline(
    means: np.ndarray,
    covs: np.ndarray,
    weights: np.ndarray,
    defensive: DefensiveStudentT,
    eps: float = 0.05,
) -> "PlainGMM":
    """Standard nonnegative additive Gaussian mixture with identical defensive floor."""
    return PlainGMM(means=means, covs=covs, weights=weights, defensive=defensive, eps=eps)


class PlainGMM:
    """Classical additive nonnegative GMM with defensive Student-t floor (control baseline)."""

    def __init__(
        self,
        means: np.ndarray,
        covs: np.ndarray,
        weights: np.ndarray,
        defensive: DefensiveStudentT,
        eps: float = 0.05,
    ) -> None:
        self.means = np.asarray(means, dtype=np.float64)
        self.covs = np.asarray(covs, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / np.sum(w)
        self.log_weights = np.log(self.weights)
        self.defensive = defensive
        self.eps = float(eps)
        self.K, self.dim = self.means.shape
        self._chols = np.empty((self.K, self.dim, self.dim), dtype=np.float64)
        self._log_norms = np.empty(self.K, dtype=np.float64)
        for k in range(self.K):
            L = linalg.cholesky(self.covs[k], lower=True)
            self._chols[k] = L
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            self._log_norms[k] = -0.5 * (self.dim * np.log(2.0 * np.pi) + logdet)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = x.shape[0]
        comp = np.empty((n, self.K), dtype=np.float64)
        for k in range(self.K):
            diff = (x - self.means[k][None, :]).T
            sol = linalg.solve_triangular(self._chols[k], diff, lower=True)
            comp[:, k] = self.log_weights[k] + self._log_norms[k] - 0.5 * np.sum(sol**2, axis=0)
        log_mix = special.logsumexp(comp, axis=-1)
        if self.eps == 0.0:
            return log_mix
        return np.logaddexp(
            np.log(1.0 - self.eps) + log_mix, np.log(self.eps) + self.defensive.log_prob(x)
        )

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
        n_def = int(rng.binomial(n, self.eps)) if self.eps > 0.0 else 0
        n_mix = n - n_def
        parts = []
        if n_mix > 0:
            idx = rng.choice(self.K, size=n_mix, p=self.weights)
            z = rng.standard_normal(size=(n_mix, self.dim))
            parts.append(self.means[idx] + np.einsum("nij,nj->ni", self._chols[idx], z))
        if n_def > 0:
            parts.append(self.defensive.sample(n_def, rng))
        draws = np.vstack(parts)
        rng.shuffle(draws)
        return draws, {"n_defensive": float(n_def), "n_mix": float(n_mix)}


# ---------------------------------------------------------------------------
# Diagnostics (Pareto k-hat, ESS, Exact IS & IMH)
# ---------------------------------------------------------------------------


def estimate_pareto_khat(log_weights: np.ndarray) -> float:
    """Estimate Pareto tail index k-hat (Vehtari et al. PSIS diagnostic) via Zhang-Stephens GPD."""
    lw = np.asarray(log_weights, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    n = lw.size
    if n < 20:
        return float("nan")
    lw_shifted = lw - np.max(lw)
    w = np.exp(lw_shifted)
    w_sorted = np.sort(w)
    m = int(min(max(int(0.2 * n), 20), int(3.0 * np.sqrt(n))))
    m = min(m, n - 1)
    cutoff = w_sorted[n - m - 1]
    exc = w_sorted[n - m :] - cutoff
    exc = exc[exc > 0.0]
    if exc.size < 10:
        return 0.0
    # Zhang-Stephens (2009) empirical Bayes profile likelihood for GPD shape k
    x_max = float(exc[-1])
    x_q = float(exc[max(int(0.25 * exc.size) - 1, 0)])
    M_grid = 30 + int(np.sqrt(exc.size))
    # Candidate theta values in (-infty, 1/x_max)
    j = np.arange(1, M_grid + 1, dtype=np.float64)
    theta = (1.0 / x_max) + (1.0 - np.sqrt(M_grid / (j - 0.5))) / (3.0 * x_q)
    # Profile log-likelihood for each theta = -k / sigma:
    # k(theta) = +mean(log(1 - theta * exc))  (> 0 for heavy tail theta < 0; < 0 for theta > 0)
    arg = 1.0 - theta[:, None] * exc[None, :]
    valid = np.all(arg > 0.0, axis=1)
    theta = theta[valid]
    arg = arg[valid]
    if theta.size == 0:
        return 0.0
    k_vals = np.mean(np.log(arg), axis=1)
    # Filter degenerate zero theta
    safe = np.abs(theta) > 1e-15
    theta = theta[safe]
    k_vals = k_vals[safe]
    if theta.size == 0:
        return 0.0
    # Profile log-lik: L(theta) = -n * (log(-k / theta) + k + 1)
    sigma_vals = -k_vals / theta
    pos_sig = sigma_vals > 0.0
    if not np.any(pos_sig):
        return 0.0
    k_vals = k_vals[pos_sig]
    sigma_vals = sigma_vals[pos_sig]
    ll = -exc.size * (np.log(sigma_vals) + k_vals + 1.0)
    w_post = np.exp(ll - np.max(ll))
    w_post /= np.sum(w_post)
    k_hat = float(np.dot(w_post, k_vals))
    # Shrink slightly toward 0.5 for small tail samples (PSIS prior)
    return (exc.size * k_hat + 10.0 * 0.5) / (exc.size + 10.0)


@dataclass
class ISResult:
    draws: np.ndarray
    log_weights: np.ndarray
    weights: np.ndarray
    log_z_hat: float
    ess: float
    ess_frac: float
    pareto_k: float
    mean: np.ndarray
    var: np.ndarray
    sampler_stats: dict[str, float]


def importance_sample(
    proposal: AttPSMMixture | PlainGMM,
    target_log_prob: Callable[[np.ndarray], np.ndarray],
    n: int,
    rng: np.random.Generator,
) -> ISResult:
    """Run exact self-normalized importance sampling with a frozen proposal."""
    draws, s_stats = proposal.sample(n, rng)
    log_p = target_log_prob(draws)
    log_q = proposal.log_prob(draws)
    lw = log_p - log_q
    log_z_hat = float(special.logsumexp(lw) - np.log(n))
    log_w_norm = lw - special.logsumexp(lw)
    w = np.exp(log_w_norm)
    ess = float(1.0 / np.sum(w**2))
    mean = np.sum(draws * w[:, None], axis=0)
    var = np.sum(((draws - mean[None, :]) ** 2) * w[:, None], axis=0)
    khat = estimate_pareto_khat(lw)
    return ISResult(
        draws=draws,
        log_weights=lw,
        weights=w,
        log_z_hat=log_z_hat,
        ess=ess,
        ess_frac=ess / n,
        pareto_k=khat,
        mean=mean,
        var=var,
        sampler_stats=s_stats,
    )


@dataclass
class IMHResult:
    chain: np.ndarray
    accept_rate: float
    mean: np.ndarray
    var: np.ndarray


def run_imh(
    proposal: AttPSMMixture | PlainGMM,
    target_log_prob: Callable[[np.ndarray], np.ndarray],
    n_steps: int,
    rng: np.random.Generator,
    burnin: int = 200,
) -> IMHResult:
    """Exact Independence Metropolis-Hastings using a frozen proposal q(x)."""
    total = n_steps + burnin
    prop_x, _ = proposal.sample(total, rng)
    lw = target_log_prob(prop_x) - proposal.log_prob(prop_x)
    u = np.log(rng.uniform(size=total))

    chain = np.empty_like(prop_x)
    cur_x = prop_x[0]
    cur_lw = lw[0]
    chain[0] = cur_x
    accepted = 0
    for t in range(1, total):
        if u[t] < lw[t] - cur_lw:
            cur_x = prop_x[t]
            cur_lw = lw[t]
            if t >= burnin:
                accepted += 1
        chain[t] = cur_x

    kept = chain[burnin:]
    return IMHResult(
        chain=kept,
        accept_rate=float(accepted / max(n_steps, 1)),
        mean=np.mean(kept, axis=0),
        var=np.var(kept, axis=0),
    )


# ---------------------------------------------------------------------------
# Convenience constructors demonstrating destructive saddle & cavity carving
# ---------------------------------------------------------------------------


def make_four_modes_att_psm(
    dim: int = 2,
    sep: float = 2.0,
    lobe_sigma: float = 1.05,
    eps: float = 0.03,
) -> tuple[AttPSMMixture, PlainGMM, AttPSMMixture]:
    """Build 2-colored Att-PSM vs plain nonnegative GMM vs phi=0 amplitude mixture on 4 modes.

    When component widths overlap across saddles (lobe_sigma > true_sigma), plain GMM and
    constructive phi=0 wave mixtures pile up spurious mass along x=0 and y=0, whereas
    2-colored Att-PSM (phases {0, pi, pi, 0}) carves an exact nodal trough along both axes.
    """
    centers = np.zeros((4, dim), dtype=np.float64)
    centers[:, :2] = np.array(
        [[-sep, -sep], [-sep, sep], [sep, -sep], [sep, sep]], dtype=np.float64
    )
    covs = np.repeat((lobe_sigma**2) * np.eye(dim)[None, :, :], 4, axis=0)
    # In orthogonal dims (j >= 2), keep target width 0.65 so 6D test isolates saddle interference
    if dim > 2:
        for k in range(4):
            for j in range(2, dim):
                covs[k, j, j] = 0.65**2

    def_cov = np.eye(dim) * (0.65**2 * 2.5)
    def_cov[0, 0] = (sep + 2.0 * lobe_sigma) ** 2
    def_cov[1, 1] = (sep + 2.0 * lobe_sigma) ** 2
    defensive = DefensiveStudentT(mean=np.zeros(dim), cov=def_cov, df=4.0)

    phases_2c = assign_2color_phases(centers, covs)
    amps = np.ones(4, dtype=np.float64)
    att_psm = AttPSMMixture(centers, covs, amps, phases_2c, defensive=defensive, eps=eps)
    phi0_wave = AttPSMMixture(centers, covs, amps, np.zeros(4), defensive=defensive, eps=eps)
    plain_gmm = PlainGMM(centers, covs, np.full(4, 0.25), defensive=defensive, eps=eps)
    return att_psm, plain_gmm, phi0_wave


def fit_concave_att_psm(
    target: BenchmarkTarget,
    centers: np.ndarray,
    covs: np.ndarray,
    n_pilot: int = 4000,
    eps: float = 0.04,
    rng: np.random.Generator | None = None,
) -> tuple[AttPSMMixture, AttPSMMixture, PlainGMM]:
    """Fit signed Att-PSM (destructive cavity assist lobes) vs phi=0 wave vs plain GMM."""
    rng = np.random.default_rng(0) if rng is None else rng
    K, d = centers.shape

    # Broad defensive proposal also used for pilot probing
    mean0 = np.mean(centers, axis=0)
    spread = np.cov(centers.T) if K > 1 else np.zeros((d, d))
    spread = np.atleast_2d(spread)
    cov0 = 2.5 * (spread + np.mean(covs, axis=0)) + 0.5 * np.eye(d)
    defensive = DefensiveStudentT(mean=mean0, cov=cov0, df=4.0)

    # Generate pilot probes from broad cover + component mixture
    n_c = n_pilot // 2
    idx = rng.integers(0, K, size=n_c)
    chols = np.array([linalg.cholesky(c, lower=True) for c in covs])
    x_comp = centers[idx] + np.einsum("nij,nj->ni", chols[idx], rng.standard_normal((n_c, d)))
    x_def = defensive.sample(n_pilot - n_c, rng)
    probe_x = np.vstack([x_comp, x_def])

    # Evaluate exact pilot proposal density to get unbiased target probe weights
    pilot_gmm = PlainGMM(centers, covs, np.full(K, 1.0 / K), defensive=defensive, eps=0.5)
    lw = target.log_prob(probe_x) - pilot_gmm.log_prob(probe_x)
    w = np.exp(lw - special.logsumexp(lw))

    # Initialize signed amplitudes: lobes near low target density start negative
    lp_centers = target.log_prob(centers)
    med_lp = float(np.median(lp_centers))
    init_signed = np.where(lp_centers >= med_lp - 1.5, 1.0, -0.5)

    att_psm = fit_signed_amplitudes(
        centers, covs, probe_x, w, init_signed=init_signed, defensive=defensive, eps=eps, nonnegative=False
    )
    phi0_wave = fit_signed_amplitudes(
        centers, covs, probe_x, w, init_signed=np.ones(K), defensive=defensive, eps=eps, nonnegative=True
    )

    # Fit plain GMM weights by EM on the exact same weighted pilot probes
    log_g = np.empty((probe_x.shape[0], K), dtype=np.float64)
    for k in range(K):
        L = chols[k]
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        sol = linalg.solve_triangular(L, (probe_x - centers[k]).T, lower=True)
        log_g[:, k] = -0.5 * (d * np.log(2.0 * np.pi) + logdet + np.sum(sol**2, axis=0))
    pi_w = np.full(K, 1.0 / K)
    for _ in range(40):
        lresp = np.log(np.maximum(pi_w, 1e-15))[None, :] + log_g
        lresp -= special.logsumexp(lresp, axis=-1, keepdims=True)
        pi_w = np.sum(w[:, None] * np.exp(lresp), axis=0)
        pi_w = np.maximum(pi_w, 1e-8)
        pi_w /= np.sum(pi_w)
    plain_gmm = PlainGMM(centers, covs, pi_w, defensive=defensive, eps=eps)
    return att_psm, phi0_wave, plain_gmm
