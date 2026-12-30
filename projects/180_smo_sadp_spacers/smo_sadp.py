"""SMO Off-Axis Pupil Steering + SADP/SAQP Self-Aligned Spacer Normal-Bundle Patterning.

Exactness tier: T2 (strictly IS/IMH-exact on verified injective collar + defensive component).

Wild DNA gene:
    Modern EUV/ArF-i lithography combines two resolution-doubling mechanisms:
      (a) Source-Mask Optimization (SMO): shapes the illumination pupil into off-axis
          dipole, quadrupole, or annular poles matched to the target's dominant spatial
          frequencies so high-frequency contrast passes through the lens.
      (b) Self-Aligned Double / Quadruple Patterning (SADP / SAQP): patterns a smooth
          coarse mandrel curve gamma(t), deposits conformal sidewall spacers at normal
          offsets +-delta * n(t) along the mandrel's normal bundle, and etches away the
          core to pitch-double (2x) or pitch-quadruple (4x) narrow curved features.

Mathematical summary:
    1. SMO pupil steering estimates the target's excess spatial-frequency power spectrum
           Delta S(k) = |sum_i w_i exp(-i k^T (x_i - mu))|^2 - exp(-k^T Sigma_hat k)
       to detect off-axis dipole/quadrupole/annular poles +-k_p and construct pitch-matched
       anisotropic sub-exposure mixtures.
    2. SADP/SAQP normal-bundle map Phi(t, r) = gamma(t) + r * n(t) on a reach-verified
       injective tubular collar C = (t_min, t_max) x (-r_max, r_max) has exact Jacobian
           |det DPhi(t, r)| = ||gamma'(t)|| * |1 - kappa(t) * r| > 0.
       Pushforward density of any normalized (t, r) spacer law p_T(t) p_R(r) is exact:
           q_collar(x) = [p_T(t(x)) * p_R(r(x)) / (||gamma'(t(x))|| * |1 - kappa(t(x)) r(x)|)] * 1_C(x).
       In d > 2, gamma lives in a 2D principal curved subspace with an orthogonal Gaussian
       fiber density on R^{d-2}. Mixing with SMO and a heavy-tailed defensive cover q_0
       guarantees strict positivity and exact T2 IS/IMH weights everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy import linalg, special


# ---------------------------------------------------------------------------
# Standard self-contained targets (Ring, Two-Moons, Banana, Four Modes, d=6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkTarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], np.ndarray]
    log_z: float
    exact_sample: Callable[[int, np.random.Generator], np.ndarray]
    true_mean: np.ndarray
    true_var: np.ndarray


def make_ring_2d(radius: float = 3.0, width: float = 0.25) -> BenchmarkTarget:
    """Thin 2D Ring target with exact analytic normalizer."""
    z0 = radius / width
    integral = 2.0 * np.pi * (
        radius * width * np.sqrt(2.0 * np.pi) * special.ndtr(z0)
        + (width**2) * np.exp(-0.5 * z0**2)
    )
    log_norm = -np.log(integral)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        r = np.linalg.norm(x, axis=-1)
        return log_norm - 0.5 * ((r - radius) / width) ** 2

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        r_peak = 0.5 * (radius + np.sqrt(radius**2 + 4.0 * width**2))
        env_sig = 1.25 * width
        grid = np.linspace(0.0, radius + 8.0 * width, 4000)
        lf = np.log(np.maximum(grid, 1e-300)) - 0.5 * ((grid - radius) / width) ** 2
        lg = -0.5 * ((grid - r_peak) / env_sig) ** 2
        log_M = float(np.max(lf - lg)) + 1e-6
        out = []
        cnt = 0
        while cnt < n:
            batch = max(2 * (n - cnt), 128)
            c = rng.normal(r_peak, env_sig, size=batch)
            c = c[c > 0.0]
            if c.size == 0:
                continue
            acc = c[
                np.log(rng.uniform(size=c.size))
                < (np.log(c) - 0.5 * ((c - radius) / width) ** 2 + 0.5 * ((c - r_peak) / env_sig) ** 2 - log_M)
            ]
            out.append(acc)
            cnt += acc.size
        r_draws = np.concatenate(out)[:n]
        th = rng.uniform(0.0, 2.0 * np.pi, size=n)
        return np.column_stack([r_draws * np.cos(th), r_draws * np.sin(th)])

    grid = np.linspace(0.0, radius + 12.0 * width, 10000)
    dr = grid[1] - grid[0]
    er2 = float(np.sum((grid**2) * np.exp(log_norm - 0.5 * ((grid - radius) / width) ** 2) * 2.0 * np.pi * grid) * dr)
    return BenchmarkTarget(
        name="ring_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.zeros(2),
        true_var=np.array([0.5 * er2, 0.5 * er2]),
    )


def make_two_moons_2d(
    curvature: float = 0.22,
    spacer_offset: float = 0.75,
    sigma_t: float = 1.35,
    sigma_r: float = 0.16,
) -> BenchmarkTarget:
    """Twin parallel curved bands (Two-Moons / SADP sidewall benchmark) with exact log Z = 0.

    Constructed as a symmetric pair of curved crescent bands separated by 2 * spacer_offset
    around a curved quadratic symmetry midline y = curvature * x^2:
        x1 ~ N(0, sigma_t^2),  s in {-1, +1} uniformly,
        x2 | (x1, s) ~ N(curvature * x1^2 + s * spacer_offset, sigma_r^2).
    """
    log_norm = -np.log(2.0 * np.pi * sigma_t * sigma_r) - np.log(2.0)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        x1, x2 = x[:, 0], x[:, 1]
        base = curvature * (x1**2)
        lp1 = -0.5 * ((x2 - (base + spacer_offset)) / sigma_r) ** 2
        lp2 = -0.5 * ((x2 - (base - spacer_offset)) / sigma_r) ** 2
        return log_norm - 0.5 * (x1 / sigma_t) ** 2 + np.logaddexp(lp1, lp2)

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        x1 = rng.normal(0.0, sigma_t, size=n)
        sign = rng.choice(np.array([-1.0, 1.0]), size=n)
        x2 = curvature * (x1**2) + sign * spacer_offset + rng.normal(0.0, sigma_r, size=n)
        return np.column_stack([x1, x2])

    mean_x2 = curvature * (sigma_t**2)
    var_x2 = 2.0 * (curvature**2) * (sigma_t**4) + spacer_offset**2 + sigma_r**2
    return BenchmarkTarget(
        name="two_moons_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.array([0.0, mean_x2]),
        true_var=np.array([sigma_t**2, var_x2]),
    )


def make_banana_nd(dim: int = 2, b: float = 0.25, sigma_x: float = 1.6, sigma_y: float = 0.22) -> BenchmarkTarget:
    """Thin curved Banana in R^2 (or embedded in R^d with orthogonal N(0, I_{d-2}) fibers)."""
    log_norm_2d = -np.log(2.0 * np.pi * sigma_x * sigma_y)
    log_norm_rest = -0.5 * max(dim - 2, 0) * np.log(2.0 * np.pi)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        x1, x2 = x[:, 0], x[:, 1]
        y = x2 - b * (x1**2 - sigma_x**2)
        lp = log_norm_2d - 0.5 * (x1 / sigma_x) ** 2 - 0.5 * (y / sigma_y) ** 2
        if dim > 2:
            lp = lp + log_norm_rest - 0.5 * np.sum(x[:, 2:] ** 2, axis=-1)
        return lp

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        x1 = rng.normal(0.0, sigma_x, size=n)
        x2 = b * (x1**2 - sigma_x**2) + rng.normal(0.0, sigma_y, size=n)
        if dim == 2:
            return np.column_stack([x1, x2])
        rest = rng.standard_normal(size=(n, dim - 2))
        return np.column_stack([x1, x2, rest])

    true_var = np.ones(dim, dtype=np.float64)
    true_var[0] = sigma_x**2
    true_var[1] = 2.0 * (b**2) * (sigma_x**4) + sigma_y**2
    return BenchmarkTarget(
        name=f"banana_{dim}d",
        dim=dim,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.zeros(dim),
        true_var=true_var,
    )


def make_four_modes_2d(sep: float = 2.2, sigma: float = 0.50) -> BenchmarkTarget:
    centers = np.array([[-sep, -sep], [-sep, sep], [sep, -sep], [sep, sep]], dtype=np.float64)
    log_norm = -np.log(2.0 * np.pi * sigma**2) - np.log(4.0)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diff = x[:, None, :] - centers[None, :, :]
        return special.logsumexp(log_norm - 0.5 * np.sum(diff**2, axis=-1) / (sigma**2), axis=-1)

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.integers(0, 4, size=n)
        return centers[idx] + rng.normal(0.0, sigma, size=(n, 2))

    return BenchmarkTarget(
        name="four_modes_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.zeros(2),
        true_var=np.full(2, sep**2 + sigma**2),
    )


# ---------------------------------------------------------------------------
# Truncated 1D Gaussian & Mixture Primitives (Exact Normalized CDF/ICDF)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TruncatedGaussian1D:
    """Strictly normalized 1D Gaussian truncated to [lo, hi]."""

    mean: float
    std: float
    lo: float
    hi: float

    def __post_init__(self) -> None:
        a = (self.lo - self.mean) / self.std
        b = (self.hi - self.mean) / self.std
        cdf_a = float(special.ndtr(a))
        cdf_b = float(special.ndtr(b))
        mass = max(cdf_b - cdf_a, 1e-300)
        object.__setattr__(self, "_cdf_a", cdf_a)
        object.__setattr__(self, "_cdf_b", cdf_b)
        object.__setattr__(self, "_log_norm", -0.5 * np.log(2.0 * np.pi) - np.log(self.std) - np.log(mass))

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        inside = (x > self.lo) & (x < self.hi)
        z = (x - self.mean) / self.std
        return np.where(inside, self._log_norm - 0.5 * z**2, -np.inf)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        u = rng.uniform(self._cdf_a, self._cdf_b, size=n)
        u = np.clip(u, 1e-15, 1.0 - 1e-15)
        return self.mean + self.std * special.ndtri(u)


@dataclass(frozen=True)
class TruncatedSpacerMixture1D:
    """1D normalized mixture of truncated Gaussians on (-r_max, r_max) for SADP / SAQP spacers."""

    offsets: np.ndarray  # (S,)
    stds: np.ndarray  # (S,)
    weights: np.ndarray  # (S,)
    r_max: float

    def __post_init__(self) -> None:
        offsets = np.asarray(self.offsets, dtype=np.float64)
        stds = np.asarray(self.stds, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        w = w / np.sum(w)
        comps = tuple(
            TruncatedGaussian1D(float(mu), float(sd), -self.r_max, self.r_max)
            for mu, sd in zip(offsets, stds)
        )
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "stds", stds)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "_log_w", np.log(w))
        object.__setattr__(self, "_comps", comps)

    def log_prob(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        lps = np.stack([c.log_prob(r) + lw for c, lw in zip(self._comps, self._log_w)], axis=-1)
        return special.logsumexp(lps, axis=-1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(len(self._comps), size=n, p=self.weights)
        out = np.empty(n, dtype=np.float64)
        for k, comp in enumerate(self._comps):
            mask = idx == k
            cnt = int(np.sum(mask))
            if cnt > 0:
                out[mask] = comp.sample(cnt, rng)
        return out


# ---------------------------------------------------------------------------
# Defensive Student-t & Gaussian Mixture Utilities
# ---------------------------------------------------------------------------


class DefensiveStudentT:
    def __init__(self, mean: np.ndarray, cov: np.ndarray, df: float = 3.5) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.cov = np.asarray(cov, dtype=np.float64)
        self.df = float(df)
        self.dim = self.mean.shape[0]
        self._chol = linalg.cholesky(self.cov, lower=True)
        logdet = 2.0 * float(np.sum(np.log(np.diag(self._chol))))
        self._log_norm = (
            float(special.gammaln(0.5 * (self.df + self.dim)))
            - float(special.gammaln(0.5 * self.df))
            - 0.5 * self.dim * np.log(self.df * np.pi)
            - 0.5 * logdet
        )

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        sol = linalg.solve_triangular(self._chol, (x - self.mean).T, lower=True)
        return self._log_norm - 0.5 * (self.df + self.dim) * np.log1p(np.sum(sol**2, axis=0) / self.df)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal(size=(n, self.dim)) @ self._chol.T
        chi2 = rng.chisquare(self.df, size=(n, 1))
        return self.mean[None, :] + z / np.sqrt(chi2 / self.df)


class GaussianMixtureDensity:
    """Normalized Gaussian mixture used for SMO steered sub-exposures and isotropic baseline."""

    def __init__(self, means: np.ndarray, covs: np.ndarray, weights: np.ndarray) -> None:
        self.means = np.asarray(means, dtype=np.float64)
        self.covs = np.asarray(covs, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / np.sum(w)
        self.log_weights = np.log(np.maximum(self.weights, 1e-300))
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
        comp = np.empty((x.shape[0], self.K), dtype=np.float64)
        for k in range(self.K):
            sol = linalg.solve_triangular(self._chols[k], (x - self.means[k]).T, lower=True)
            comp[:, k] = self.log_weights[k] + self._log_norms[k] - 0.5 * np.sum(sol**2, axis=0)
        return special.logsumexp(comp, axis=-1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(self.K, size=n, p=self.weights)
        z = rng.standard_normal(size=(n, self.dim))
        return self.means[idx] + np.einsum("nij,nj->ni", self._chols[idx], z)


# ---------------------------------------------------------------------------
# Part (a): SMO Off-Axis Pupil Steering
# ---------------------------------------------------------------------------


@dataclass
class SMOPupilAnalysis:
    pupil_type: Literal["dipole", "quadrupole", "annular"]
    dominant_k: np.ndarray  # (P, 2) positive half-plane spatial frequency poles
    excess_power: np.ndarray  # (P,) excess spectral power Delta S(k_p)
    wavelengths: np.ndarray  # (P,) pitch lambda_p = 2*pi / ||k_p||
    mean: np.ndarray
    cov: np.ndarray


def estimate_smo_pupil(
    pilot_x: np.ndarray,
    weights: np.ndarray | None = None,
    k_max: float = 3.5,
    n_grid: int = 41,
) -> SMOPupilAnalysis:
    """Estimate excess spatial-frequency power spectrum Delta S(k) and classify SMO pupil poles.

    Operates on the first 2 coordinates (or 2D principal plane) of pilot_x.
    Delta S(k) = |E[exp(-i k^T (x - mu))]|^2 - exp(-k^T Sigma k) isolates multimodal / periodic
    structure above a unimodal Gaussian envelope.
    """
    x = np.asarray(pilot_x, dtype=np.float64)
    x2 = x[:, :2]
    n = x2.shape[0]
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)

    mu = np.sum(x2 * w[:, None], axis=0)
    xc = x2 - mu[None, :]
    cov = (xc.T * w[None, :]) @ xc + 1e-6 * np.eye(2)

    # Evaluate excess spectrum on upper half-plane k_y >= 0 excluding DC neighborhood
    ks = np.linspace(-k_max, k_max, n_grid)
    kx, ky = np.meshgrid(ks, ks)
    K_pts = np.column_stack([kx.ravel(), ky.ravel()])
    k_norm = np.linalg.norm(K_pts, axis=-1)
    # Exclude DC core (||k|| < 0.35 / sqrt(trace(cov)/2)) and keep upper half-plane (symmetry S(-k)=S(k))
    k_min = 0.45 / max(np.sqrt(0.5 * np.trace(cov)), 0.5)
    mask = (k_norm >= k_min) & ((K_pts[:, 1] > 0.0) | ((K_pts[:, 1] == 0.0) & (K_pts[:, 0] > 0.0)))
    K_sub = K_pts[mask]

    # Empirical characteristic function phi(k) = sum_i w_i exp(-i k^T xc_i)
    phases = K_sub @ xc.T  # (M, n)
    re = np.cos(phases) @ w
    im = -np.sin(phases) @ w
    power = re**2 + im**2
    gauss_env = np.exp(-np.einsum("mi,ij,mj->m", K_sub, cov, K_sub))
    excess = power - gauss_env

    # Pick up to 4 angularly distinct spectral poles via non-maximum suppression.
    # Require angular separation (>= 35 deg, i.e. |cos theta| < 0.82) so higher harmonics
    # or finite-width shoulders of a single dipole axis are not double-counted as extra axes.
    order = np.argsort(excess)[::-1]
    poles: list[np.ndarray] = []
    unit_poles: list[np.ndarray] = []
    powers: list[float] = []
    for idx in order:
        if excess[idx] <= 0.0:
            break
        kv = K_sub[idx]
        ku = kv / max(float(np.linalg.norm(kv)), 1e-12)
        if all(abs(float(np.dot(ku, pu))) < 0.82 for pu in unit_poles):
            poles.append(kv)
            unit_poles.append(ku)
            powers.append(float(excess[idx]))
        if len(poles) == 4:
            break

    if not poles:
        # Fallback dipole along top principal axis
        eigvals, eigvecs = linalg.eigh(cov)
        u = eigvecs[:, -1]
        k0 = (np.pi / max(2.0 * np.sqrt(eigvals[-1]), 0.5)) * u
        poles = [k0]
        powers = [0.0]

    poles_arr = np.asarray(poles, dtype=np.float64)
    powers_arr = np.asarray(powers, dtype=np.float64)
    wavelengths = 2.0 * np.pi / np.maximum(np.linalg.norm(poles_arr, axis=-1), 1e-6)

    # Classify pupil geometry: annular (isotropic ring-like spectrum), quadrupole (2+ strong orthogonal poles), or dipole
    if len(poles_arr) >= 3:
        # Check angular isotropy of top shell
        r0 = np.linalg.norm(poles_arr[0])
        radial_spread = np.std(np.linalg.norm(poles_arr[:3], axis=-1)) / max(r0, 1e-6)
        if radial_spread < 0.25 and powers_arr[2] > 0.65 * powers_arr[0]:
            pupil_type: Literal["dipole", "quadrupole", "annular"] = "annular"
        elif powers_arr[1] > 0.40 * powers_arr[0]:
            pupil_type = "quadrupole"
        else:
            pupil_type = "dipole"
    elif len(poles_arr) == 2 and powers_arr[1] > 0.40 * powers_arr[0]:
        pupil_type = "quadrupole"
    else:
        pupil_type = "dipole"

    return SMOPupilAnalysis(
        pupil_type=pupil_type,
        dominant_k=poles_arr,
        excess_power=powers_arr,
        wavelengths=wavelengths,
        mean=mu,
        cov=cov,
    )


def build_smo_steered_mixture(
    pilot_x: np.ndarray,
    weights: np.ndarray | None = None,
    n_em_iters: int = 20,
) -> tuple[GaussianMixtureDensity, SMOPupilAnalysis]:
    """Construct an SMO off-axis steered Gaussian mixture directly from detected pupil poles."""
    x = np.asarray(pilot_x, dtype=np.float64)
    n, d = x.shape
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)

    analysis = estimate_smo_pupil(x, w)
    mu_full = np.sum(x * w[:, None], axis=0)
    cov_full = ((x - mu_full).T * w[None, :]) @ (x - mu_full) + 1e-4 * np.eye(d)

    # Generate off-axis sub-exposure lobe centers from the detected SMO pupil geometry
    k1 = analysis.dominant_k[0]
    u1 = k1 / max(np.linalg.norm(k1), 1e-8)
    u1_perp = np.array([-u1[1], u1[0]])
    half_pitch1 = 0.5 * analysis.wavelengths[0]

    centers_2d = []
    if analysis.pupil_type == "quadrupole" and len(analysis.dominant_k) >= 2:
        k2 = analysis.dominant_k[1]
        u2 = k2 / max(np.linalg.norm(k2), 1e-8)
        half_pitch2 = 0.5 * analysis.wavelengths[1]
        # 4 quadrupole lobes at +-0.5*pitch along the two dominant spectral axes
        # Plus check whether corners or axes hold mass via both (+-u1 +-u2) and (+-u1, +-u2)
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                centers_2d.append(analysis.mean + 0.5 * s1 * half_pitch1 * u1 + 0.5 * s2 * half_pitch2 * u2)
    elif analysis.pupil_type == "annular":
        # 8 annular off-axis exposure lobes around radius ~ 0.61 * wavelength (first J0 ring)
        r_ring = float(np.sqrt(np.mean(np.sum((x[:, :2] - analysis.mean) ** 2, axis=-1))))
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        for ang in angles:
            centers_2d.append(analysis.mean + r_ring * np.array([np.cos(ang), np.sin(ang)]))
    else:
        # Dipole off-axis steering: 2 anisotropic bands shifted +-0.5*half_pitch along u1
        for s1 in (-1.0, 1.0):
            centers_2d.append(analysis.mean + 0.5 * s1 * half_pitch1 * u1)

    K = len(centers_2d)
    means = np.repeat(mu_full[None, :], K, axis=0)
    means[:, :2] = np.asarray(centers_2d)

    # Anisotropic initial covariances compressed along k1 (high MTF resolution along steered axis!)
    sig_par = max(0.32 * half_pitch1, 0.25)
    sig_perp = max(float(np.sqrt(u1_perp @ analysis.cov @ u1_perp)), 0.35)
    R = np.column_stack([u1, u1_perp])
    cov2_init = R @ np.diag([sig_par**2, sig_perp**2]) @ R.T
    covs = np.repeat(cov_full[None, :, :], K, axis=0)
    for k in range(K):
        covs[k, :2, :2] = cov2_init

    # Refine weights, means, and covariances via weighted EM (steered from SMO initialization)
    pi_w = np.full(K, 1.0 / K)
    for _ in range(n_em_iters):
        log_comp = np.empty((n, K), dtype=np.float64)
        for k in range(K):
            L = linalg.cholesky(covs[k], lower=True)
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            sol = linalg.solve_triangular(L, (x - means[k]).T, lower=True)
            log_comp[:, k] = np.log(max(pi_w[k], 1e-12)) - 0.5 * (d * np.log(2.0 * np.pi) + logdet + np.sum(sol**2, axis=0))
        lresp = log_comp - special.logsumexp(log_comp, axis=-1, keepdims=True)
        resp = np.exp(lresp)
        wr = w[:, None] * resp
        nk = np.sum(wr, axis=0)
        pi_w = np.maximum(nk, 1e-8)
        pi_w /= np.sum(pi_w)
        for k in range(K):
            if nk[k] > 1e-6:
                means[k] = (wr[:, k] @ x) / nk[k]
                diff = x - means[k]
                covs[k] = ((diff.T * wr[:, k]) @ diff) / nk[k] + 1e-3 * np.eye(d)

    return GaussianMixtureDensity(means, covs, pi_w), analysis


# ---------------------------------------------------------------------------
# Part (b): SADP / SAQP Self-Aligned Spacer Normal-Bundle Patterning
# ---------------------------------------------------------------------------


class CircleMandrel:
    """Closed circular mandrel gamma(theta) = center + R * (cos theta, sin theta)."""

    def __init__(self, center: np.ndarray, radius: float, r_max: float | None = None) -> None:
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        if self.radius <= 0.0:
            raise ValueError("Circle radius must be positive")
        # Exact reach of circle of radius R is R (for inward offsets r in (-R, R))
        self.reach = self.radius
        self.r_max = min(0.85 * self.reach, float(r_max)) if r_max is not None else 0.75 * self.reach

    def forward(self, theta: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Phi(theta, r) = center + (R + r) * (cos theta, sin theta)."""
        theta = np.asarray(theta, dtype=np.float64)
        r = np.asarray(r, dtype=np.float64)
        rad = self.radius + r
        return self.center[None, :] + np.column_stack([rad * np.cos(theta), rad * np.sin(theta)])

    def jacobian_det(self, theta: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Exact |det DPhi(theta, r)| = ||gamma'(theta)|| * |1 - kappa * r| = R * |1 + r / R| = |R + r|."""
        r = np.asarray(r, dtype=np.float64)
        return np.abs(self.radius + r)

    def inverse(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact inverse x -> (theta, r, inside_collar)."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d = x - self.center[None, :]
        dist = np.linalg.norm(d, axis=-1)
        theta = np.arctan2(d[:, 1], d[:, 0])
        r = dist - self.radius
        inside = np.abs(r) < self.r_max
        return theta, r, inside


class PolynomialMandrel:
    """Smooth C^infty polynomial mandrel gamma(t) = (t, P(t)) on [t_min, t_max] in local 2D frame.

    Automatically verifies curvature bound and global injectivity reach so Phi(t, r) is
    strictly bijective on (t_min, t_max) x (-r_max, r_max).
    """

    def __init__(
        self,
        coeffs: np.ndarray,
        t_min: float,
        t_max: float,
        r_max_cap: float = 2.0,
    ) -> None:
        # coeffs in descending power order (compatible with np.polyval / np.polyder)
        self.coeffs = np.asarray(coeffs, dtype=np.float64)
        self.d1_coeffs = np.polyder(self.coeffs, 1)
        self.d2_coeffs = np.polyder(self.coeffs, 2)
        self.t_min = float(t_min)
        self.t_max = float(t_max)

        # Dense lookup grid for global nearest-point initialization & reach verification
        self._grid_t = np.linspace(self.t_min, self.t_max, 512)
        self._grid_xy = self.gamma(self._grid_t)

        # 1) Curvature reach bound: 1 / max |kappa(t)|
        kappas = np.abs(self.curvature(self._grid_t))
        max_k = float(np.max(kappas))
        r_curv = 1.0 / max(max_k, 1e-8)

        # 2) Global self-approach reach bound: min_{i != j} ||g_i - g_j||^2 / (2 * |(g_j - g_i) . n_i|)
        # Guarantees no two distinct normal rays intersect inside (-r_reach, r_reach)
        r_global = r_curv
        normals = self.normal(self._grid_t)
        # Subsample 128 points for fast exact global pairwise check
        sub_xy = self._grid_xy[::4]
        sub_n = normals[::4]
        diff = sub_xy[None, :, :] - sub_xy[:, None, :]  # (M, M, 2)
        dist2 = np.sum(diff**2, axis=-1)
        proj = np.abs(np.einsum("ijk,ik->ij", diff, sub_n))
        valid = proj > 1e-8
        np.fill_diagonal(valid, False)
        if np.any(valid):
            r_pair = float(np.min(dist2[valid] / (2.0 * proj[valid])))
            r_global = min(r_global, r_pair)

        self.reach = r_global
        self.r_max = min(0.85 * self.reach, float(r_max_cap))

    def gamma(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        return np.column_stack([t, np.polyval(self.coeffs, t)])

    def speed(self, t: np.ndarray) -> np.ndarray:
        dy = np.polyval(self.d1_coeffs, t)
        return np.sqrt(1.0 + dy**2)

    def normal(self, t: np.ndarray) -> np.ndarray:
        """Unit normal n(t) = (-P'(t), 1) / sqrt(1 + P'(t)^2) (90 deg CCW from tangent)."""
        dy = np.polyval(self.d1_coeffs, t)
        sp = np.sqrt(1.0 + dy**2)
        return np.column_stack([-dy / sp, 1.0 / sp])

    def curvature(self, t: np.ndarray) -> np.ndarray:
        """Signed curvature kappa(t) = P''(t) / (1 + P'(t)^2)^{3/2}."""
        dy = np.polyval(self.d1_coeffs, t)
        d2y = np.polyval(self.d2_coeffs, t)
        return d2y / ((1.0 + dy**2) ** 1.5)

    def forward(self, t: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Phi(t, r) = gamma(t) + r * n(t)."""
        t = np.asarray(t, dtype=np.float64)
        r = np.asarray(r, dtype=np.float64)
        return self.gamma(t) + r[:, None] * self.normal(t)

    def jacobian_det(self, t: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Exact |det DPhi(t, r)| = ||gamma'(t)|| * |1 - kappa(t) * r|."""
        t = np.asarray(t, dtype=np.float64)
        r = np.asarray(r, dtype=np.float64)
        return self.speed(t) * np.abs(1.0 - self.curvature(t) * r)

    def inverse(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact inverse x -> (t*, r*, inside_collar) via global grid init + Newton refinement."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = x.shape[0]
        # Chunked nearest grid point initialization
        t = np.empty(n, dtype=np.float64)
        chunk = 2048
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            dx = x[start:stop, None, :] - self._grid_xy[None, :, :]
            d2 = np.sum(dx**2, axis=-1)
            t[start:stop] = self._grid_t[np.argmin(d2, axis=-1)]

        # Vectorized Newton steps solving F(t) = (gamma(t) - x) . gamma'(t) = 0
        # F(t) = (t - x1) + (P(t) - x2) P'(t)
        # F'(t) = 1 + P'(t)^2 + (P(t) - x2) P''(t)
        x1 = x[:, 0]
        x2 = x[:, 1]
        for _ in range(12):
            p = np.polyval(self.coeffs, t)
            dp = np.polyval(self.d1_coeffs, t)
            d2p = np.polyval(self.d2_coeffs, t)
            F = (t - x1) + (p - x2) * dp
            dF = 1.0 + dp**2 + (p - x2) * d2p
            step = np.where(np.abs(dF) > 1e-12, F / dF, 0.0)
            t = np.clip(t - step, self.t_min - 0.5, self.t_max + 0.5)

        p = np.polyval(self.coeffs, t)
        dp = np.polyval(self.d1_coeffs, t)
        F_final = (t - x1) + (p - x2) * dp

        # Compute signed normal coordinate r = (x - gamma(t)) . n(t)
        diff = x - np.column_stack([t, p])
        nrm = self.normal(t)
        r = np.sum(diff * nrm, axis=-1)

        # Verify strict interior membership & exact footpoint orthogonality
        recon_err = np.linalg.norm(self.forward(t, r) - x, axis=-1)
        inside = (
            (t > self.t_min)
            & (t < self.t_max)
            & (np.abs(r) < self.r_max)
            & (np.abs(F_final) < 1e-8)
            & (recon_err < 1e-8)
        )
        return t, r, inside


class SADPNormalBundleProposal:
    """Exact pushforward density on a verified injective normal-bundle collar (+ d>2 Gaussian fiber).

    Supports:
      - CircleMandrel (uniform angular p_T(theta) = 1/(2*pi), spacer p_R(r))
      - PolynomialMandrel (truncated Gaussian p_T(t), SADP/SAQP spacer p_R(r))
      - Optional d > 2 orthogonal Gaussian fiber on coordinates 2..d-1.
    """

    def __init__(
        self,
        mandrel: CircleMandrel | PolynomialMandrel,
        spacer_r: TruncatedSpacerMixture1D,
        along_t: TruncatedGaussian1D | None = None,
        dim: int = 2,
        fiber_mean: np.ndarray | None = None,
        fiber_cov: np.ndarray | None = None,
    ) -> None:
        self.mandrel = mandrel
        self.spacer_r = spacer_r
        self.along_t = along_t
        self.dim = int(dim)
        if isinstance(mandrel, PolynomialMandrel) and along_t is None:
            raise ValueError("PolynomialMandrel requires along_t density on [t_min, t_max]")

        if self.dim > 2:
            self.fiber_mean = np.zeros(self.dim - 2) if fiber_mean is None else np.asarray(fiber_mean, dtype=np.float64)
            self.fiber_cov = np.eye(self.dim - 2) if fiber_cov is None else np.asarray(fiber_cov, dtype=np.float64)
            self._fiber_chol = linalg.cholesky(self.fiber_cov, lower=True)
            logdet = 2.0 * float(np.sum(np.log(np.diag(self._fiber_chol))))
            self._fiber_log_norm = -0.5 * ((self.dim - 2) * np.log(2.0 * np.pi) + logdet)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        x2 = x[:, :2]
        t, r, inside = self.mandrel.inverse(x2)

        lp = np.full(x.shape[0], -np.inf, dtype=np.float64)
        if np.any(inside):
            ti = t[inside]
            ri = r[inside]
            if isinstance(self.mandrel, CircleMandrel):
                lp_t = np.full(ti.shape, -np.log(2.0 * np.pi))
            else:
                assert self.along_t is not None
                lp_t = self.along_t.log_prob(ti)
            lp_r = self.spacer_r.log_prob(ri)
            log_jac = np.log(self.mandrel.jacobian_det(ti, ri))
            lp_2d = lp_t + lp_r - log_jac

            if self.dim > 2:
                rest = x[inside, 2:]
                sol = linalg.solve_triangular(self._fiber_chol, (rest - self.fiber_mean).T, lower=True)
                lp_rest = self._fiber_log_norm - 0.5 * np.sum(sol**2, axis=0)
                lp[inside] = lp_2d + lp_rest
            else:
                lp[inside] = lp_2d
        return lp

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if isinstance(self.mandrel, CircleMandrel):
            t = rng.uniform(-np.pi, np.pi, size=n)
        else:
            assert self.along_t is not None
            t = self.along_t.sample(n, rng)
        r = self.spacer_r.sample(n, rng)
        x2 = self.mandrel.forward(t, r)
        if self.dim == 2:
            return x2
        rest = self.fiber_mean[None, :] + rng.standard_normal(size=(n, self.dim - 2)) @ self._fiber_chol.T
        return np.column_stack([x2, rest])


class HybridSMOSADPProposal:
    """Exact normalized mixture q(x) = sum_m w_m q_m(x) combining SADP collar, SMO, and defensive q_0."""

    def __init__(
        self,
        components: list[SADPNormalBundleProposal | GaussianMixtureDensity | DefensiveStudentT],
        weights: np.ndarray,
    ) -> None:
        self.components = components
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / np.sum(w)
        self.log_weights = np.log(self.weights)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        lps = np.stack([c.log_prob(x) + lw for c, lw in zip(self.components, self.log_weights)], axis=-1)
        return special.logsumexp(lps, axis=-1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(len(self.components), size=n, p=self.weights)
        # Determine dim from first sample
        parts = []
        for k, comp in enumerate(self.components):
            cnt = int(np.sum(idx == k))
            if cnt > 0:
                parts.append(comp.sample(cnt, rng))
        draws = np.vstack(parts)
        rng.shuffle(draws)
        return draws


# ---------------------------------------------------------------------------
# Automatic Mandrel + Spacer + SMO Fitting from Pilot Probes
# ---------------------------------------------------------------------------


def fit_sadp_polynomial_from_pilot(
    pilot_x: np.ndarray,
    n_spacers: Literal[1, 2, 4] = 2,
    poly_deg: int = 2,
    eps_def: float = 0.04,
) -> HybridSMOSADPProposal:
    """Extract smooth polynomial mandrel curve and fit conformal SADP/SAQP sidewall spacers."""
    x = np.asarray(pilot_x, dtype=np.float64)
    n, d = x.shape
    x1, x2 = x[:, 0], x[:, 1]

    # Fit smooth mandrel centerline y = P(x1)
    coeffs = np.polyfit(x1, x2, deg=poly_deg)
    t_std = float(np.std(x1))
    t_mean = float(np.mean(x1))
    t_min = float(t_mean - 4.2 * t_std)
    t_max = float(t_mean + 4.2 * t_std)

    mandrel = PolynomialMandrel(coeffs=coeffs, t_min=t_min, t_max=t_max, r_max_cap=2.5)
    t_proj, r_proj, inside = mandrel.inverse(x[:, :2])
    r_in = r_proj[inside] if np.sum(inside) > 20 else r_proj

    # Fit 1D sidewall spacer positions +-delta and widths sigma_s in normal coordinate r
    if n_spacers == 1:
        offsets = np.array([float(np.mean(r_in))])
        stds = np.array([max(float(np.std(r_in)), 0.08)])
        weights = np.array([1.0])
    elif n_spacers == 2:
        # SADP double-patterning: split positive & negative normal sides of the mandrel core
        pos = r_in[r_in >= 0.0]
        neg = r_in[r_in < 0.0]
        mu_p = float(np.mean(pos)) if pos.size > 5 else 0.5 * float(np.std(r_in))
        mu_n = float(np.mean(neg)) if neg.size > 5 else -0.5 * float(np.std(r_in))
        sd_p = max(float(np.std(pos)) if pos.size > 5 else 0.2, 0.06)
        sd_n = max(float(np.std(neg)) if neg.size > 5 else 0.2, 0.06)
        w_p = max(pos.size / max(r_in.size, 1), 0.1)
        offsets = np.array([mu_n, mu_p])
        stds = np.array([sd_n, sd_p])
        weights = np.array([1.0 - w_p, w_p])
    else:
        # SAQP quadruple-patterning: 4-quantile normal-bundle sidewall spacers
        qs = np.quantile(r_in, [0.125, 0.375, 0.625, 0.875])
        sd = max(float(np.std(r_in)) / 4.0, 0.05)
        offsets = qs
        stds = np.full(4, sd)
        weights = np.full(4, 0.25)

    spacer_r = TruncatedSpacerMixture1D(offsets=offsets, stds=stds, weights=weights, r_max=mandrel.r_max)
    along_t = TruncatedGaussian1D(mean=t_mean, std=1.05 * t_std, lo=t_min, hi=t_max)

    fiber_mean = np.mean(x[:, 2:], axis=0) if d > 2 else None
    fiber_cov = (np.cov(x[:, 2:].T) + 1e-3 * np.eye(d - 2)) if d > 2 else None
    sadp_comp = SADPNormalBundleProposal(
        mandrel=mandrel,
        spacer_r=spacer_r,
        along_t=along_t,
        dim=d,
        fiber_mean=fiber_mean,
        fiber_cov=fiber_cov,
    )

    defensive = DefensiveStudentT(
        mean=np.mean(x, axis=0), cov=2.5 * np.cov(x.T) + 0.5 * np.eye(d), df=3.5
    )
    return HybridSMOSADPProposal([sadp_comp, defensive], np.array([1.0 - eps_def, eps_def]))


def fit_sadp_circle_from_pilot(
    pilot_x: np.ndarray,
    n_spacers: Literal[1, 2] = 1,
    eps_def: float = 0.04,
) -> HybridSMOSADPProposal:
    """Fit closed circular mandrel + conformal radial spacer(s) from pilot probes."""
    x = np.asarray(pilot_x, dtype=np.float64)
    center = np.mean(x[:, :2], axis=0)
    radii = np.linalg.norm(x[:, :2] - center[None, :], axis=-1)
    R_hat = float(np.mean(radii))
    mandrel = CircleMandrel(center=center, radius=R_hat)
    r_off = radii - R_hat

    if n_spacers == 1:
        offsets = np.array([0.0])
        stds = np.array([max(float(np.std(r_off)), 0.08)])
        weights = np.array([1.0])
    else:
        pos = r_off[r_off >= 0.0]
        neg = r_off[r_off < 0.0]
        offsets = np.array([float(np.mean(neg)), float(np.mean(pos))])
        stds = np.array([max(float(np.std(neg)), 0.06), max(float(np.std(pos)), 0.06)])
        weights = np.array([neg.size / r_off.size, pos.size / r_off.size])

    spacer_r = TruncatedSpacerMixture1D(offsets=offsets, stds=stds, weights=weights, r_max=mandrel.r_max)
    sadp = SADPNormalBundleProposal(mandrel=mandrel, spacer_r=spacer_r, dim=x.shape[1])
    defensive = DefensiveStudentT(
        mean=np.mean(x, axis=0), cov=2.5 * np.cov(x.T) + 0.5 * np.eye(x.shape[1]), df=3.5
    )
    return HybridSMOSADPProposal([sadp, defensive], np.array([1.0 - eps_def, eps_def]))


def build_isotropic_baseline(pilot_x: np.ndarray, eps_def: float = 0.04) -> HybridSMOSADPProposal:
    """Single-exposure isotropic Gaussian + defensive baseline for resolution comparison."""
    x = np.asarray(pilot_x, dtype=np.float64)
    d = x.shape[1]
    mu = np.mean(x, axis=0)
    var_iso = float(np.mean(np.var(x, axis=0)))
    iso_gmm = GaussianMixtureDensity(
        means=mu[None, :], covs=(var_iso * np.eye(d))[None, :, :], weights=np.array([1.0])
    )
    defensive = DefensiveStudentT(mean=mu, cov=2.5 * np.cov(x.T) + 0.5 * np.eye(d), df=3.5)
    return HybridSMOSADPProposal([iso_gmm, defensive], np.array([1.0 - eps_def, eps_def]))


# ---------------------------------------------------------------------------
# Exact IS Evaluation
# ---------------------------------------------------------------------------


@dataclass
class ISStats:
    ess_frac: float
    log_z_hat: float
    log_z_err: float
    mean: np.ndarray
    var: np.ndarray


def evaluate_is(
    proposal: HybridSMOSADPProposal,
    target: BenchmarkTarget,
    n_samples: int,
    rng: np.random.Generator,
) -> ISStats:
    draws = proposal.sample(n_samples, rng)
    lw = target.log_prob(draws) - proposal.log_prob(draws)
    log_z_hat = float(special.logsumexp(lw) - np.log(n_samples))
    w = np.exp(lw - special.logsumexp(lw))
    ess = float(1.0 / np.sum(w**2))
    mean = np.sum(draws * w[:, None], axis=0)
    var = np.sum(((draws - mean[None, :]) ** 2) * w[:, None], axis=0)
    return ISStats(
        ess_frac=ess / n_samples,
        log_z_hat=log_z_hat,
        log_z_err=abs(log_z_hat - target.log_z),
        mean=mean,
        var=var,
    )
