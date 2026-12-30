"""Kelvin-Mobius Conformal Sphere-Inversion Kaleidoscope (Wild DNA #167, T2 MH-exact).

Uses exact d-dimensional Kelvin sphere inversions:

    iota_{c, R}(x) = c + (R^2 / ||x - c||^2) * (x - c)

over a frozen symmetric dictionary of osculating, inter-mode, and throat-mouth
scale-matching spheres {(c_m, R_m)}_{m=1}^M. Each inversion is an exact conformal
involution (iota o iota = id) whose Jacobian matrix is a scaled Householder reflection:

    D iota_{c, R}(x) = (R^2 / ||x - c||^2) * (I_d - 2 u u^T / ||u||^2),   u = x - c

giving the closed-form scalar Jacobian determinant:

    |det D iota_{c, R}(x)| = (R / ||x - c||)^{2d}.

Choosing a sphere index m independently of x yields exact involutive Metropolis-Hastings
detailed balance:

    alpha(x -> x') = min(1, exp(log pi(x') - log pi(x) + 2d * log(R_m / ||x - c_m||))).

Paired with a local RWM or HMC kernel for ergodicity, the kaleidoscope performs exact
non-local jumps across zero-density mode chasms and conformal scale-matched jumps
between Neal's Funnel throat and mouth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class InversionSphere:
    """A d-dimensional inversion sphere S(center, radius)."""

    center: np.ndarray
    radius: float
    label: str = ""

    def __post_init__(self) -> None:
        c = np.asarray(self.center, dtype=np.float64)
        if c.ndim != 1:
            raise ValueError(f"center must be 1D, got shape {c.shape}")
        if self.radius <= 0.0 or not np.isfinite(self.radius):
            raise ValueError(f"radius must be finite positive, got {self.radius}")
        object.__setattr__(self, "center", c)
        object.__setattr__(self, "radius", float(self.radius))

    @property
    def dim(self) -> int:
        return int(self.center.shape[0])


def kelvin_invert(
    x: np.ndarray,
    center: np.ndarray,
    radius: float,
    singularity_eps: float = 1e-10,
) -> tuple[np.ndarray, float, bool]:
    """Apply exact d-dimensional Kelvin sphere inversion.

    Returns (x_inv, log_abs_det_jac, valid). The guard `singularity_eps < r < R^2 / singularity_eps`
    is symmetric under involution, preserving exact detailed balance.
    """
    u = x - center
    r2 = float(np.dot(u, u))
    r = float(np.sqrt(r2))
    r2_sphere = radius * radius
    if r <= singularity_eps or r >= r2_sphere / singularity_eps:
        return x.copy(), 0.0, False

    scale = r2_sphere / r2
    x_inv = center + scale * u
    d = x.shape[0]
    log_det = d * (2.0 * np.log(radius) - np.log(r2))
    return x_inv, float(log_det), True


def kelvin_jacobian_matrix(
    x: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Exact analytical Jacobian matrix D iota_{c, R}(x)."""
    u = x - center
    r2 = float(np.dot(u, u))
    d = x.shape[0]
    scale = (radius * radius) / r2
    return scale * (np.eye(d) - 2.0 * np.outer(u, u) / r2)


def make_inter_mode_sphere(
    m_a: np.ndarray,
    m_b: np.ndarray,
    sigma_a: float = 1.0,
    sigma_b: float = 1.0,
    iso_gamma: float = 4.0,
    label: str = "inter_mode",
) -> InversionSphere:
    """Construct an inversion sphere mapping m_a <-> m_b with local scale matching.

    When sigma_b > sigma_a, placing the center c = m_a - gamma * (m_b - m_a) with
    gamma = sigma_a / (sigma_b - sigma_a) and R = ||m_b - m_a|| * sqrt(gamma * (gamma + 1))
    satisfies iota(m_a) = m_b, iota(m_b) = m_a, and ||D iota(m_a)|| = sigma_b / sigma_a.
    """
    a = np.asarray(m_a, dtype=np.float64)
    b = np.asarray(m_b, dtype=np.float64)
    sa = float(max(sigma_a, 1e-6))
    sb = float(max(sigma_b, 1e-6))
    if sa > sb:
        a, b = b, a
        sa, sb = sb, sa

    diff = b - a
    dist = float(np.linalg.norm(diff))
    if dist < 1e-9:
        raise ValueError("Mode centers must be distinct to construct an inter-mode sphere.")

    ratio = sb / sa
    if ratio < 1.08:
        gamma = float(iso_gamma)
    else:
        gamma = float(np.clip(1.0 / (ratio - 1.0), 0.05, 20.0))

    center = a - gamma * diff
    radius = dist * np.sqrt(gamma * (gamma + 1.0))
    return InversionSphere(center=center, radius=float(radius), label=label)


def make_throat_mouth_spheres(
    dim: int,
    axis: int,
    pairs: list[tuple[float, float]],
    scale_fn: Callable[[float], float] = lambda y: float(np.exp(0.5 * y)),
) -> list[InversionSphere]:
    """Construct conformal scale-matched spheres pairing funnel throat & mouth points."""
    spheres: list[InversionSphere] = []
    for y_lo, y_hi in pairs:
        p_lo = np.zeros(dim, dtype=np.float64)
        p_hi = np.zeros(dim, dtype=np.float64)
        p_lo[axis] = y_lo
        p_hi[axis] = y_hi
        spheres.append(
            make_inter_mode_sphere(
                p_lo,
                p_hi,
                sigma_a=scale_fn(y_lo),
                sigma_b=scale_fn(y_hi),
                label=f"throat_mouth({y_lo:.2f}<->{y_hi:.2f})",
            )
        )
    return spheres


def make_osculating_spheres(
    centers: np.ndarray,
    radii: np.ndarray,
    label_prefix: str = "osculating",
) -> list[InversionSphere]:
    """Create a family of osculating curvature spheres."""
    spheres: list[InversionSphere] = []
    for idx, (c, r) in enumerate(zip(centers, radii)):
        spheres.append(InversionSphere(center=np.asarray(c, dtype=np.float64), radius=float(r), label=f"{label_prefix}_{idx}"))
    return spheres


def build_dictionary_from_modes(
    mode_centers: np.ndarray,
    mode_scales: np.ndarray | None = None,
    iso_gamma: float = 5.0,
) -> list[InversionSphere]:
    """Construct all pairwise inter-mode inversion spheres (both orientations if isotropic)."""
    centers = np.asarray(mode_centers, dtype=np.float64)
    k = centers.shape[0]
    if mode_scales is None:
        scales = np.ones(k, dtype=np.float64)
    else:
        scales = np.asarray(mode_scales, dtype=np.float64)

    spheres: list[InversionSphere] = []
    for i in range(k):
        for j in range(i + 1, k):
            spheres.append(
                make_inter_mode_sphere(
                    centers[i],
                    centers[j],
                    sigma_a=float(scales[i]),
                    sigma_b=float(scales[j]),
                    iso_gamma=iso_gamma,
                    label=f"mode_{i}_{j}",
                )
            )
            # Also add the opposite-side gentle sphere for symmetric curvature coverage
            if abs(scales[i] - scales[j]) / max(scales[i], scales[j]) < 0.15:
                spheres.append(
                    make_inter_mode_sphere(
                        centers[j],
                        centers[i],
                        sigma_a=float(scales[j]),
                        sigma_b=float(scales[i]),
                        iso_gamma=iso_gamma,
                        label=f"mode_{j}_{i}",
                    )
                )
    return spheres


@dataclass
class KaleidoscopeConfig:
    """Configuration for the Kelvin-Mobius Kaleidoscope MCMC sampler."""

    p_invert: float = 0.40
    local_kernel: str = "rwm"  # "rwm" or "hmc"
    rwm_scale: float = 0.45
    hmc_step_size: float = 0.15
    hmc_n_steps: int = 8
    singularity_eps: float = 1e-10


@dataclass
class KaleidoscopeResult:
    """Samples and diagnostics returned by `KelvinKaleidoscopeSampler.sample`."""

    samples: np.ndarray
    invert_accept_rate: float
    local_accept_rate: float
    n_invert_proposals: int
    n_invert_accepted: int
    n_local_proposals: int
    n_local_accepted: int


class KelvinKaleidoscopeSampler:
    """T2 MH-exact Kelvin-Mobius sphere-inversion kaleidoscope + local kernel."""

    def __init__(
        self,
        log_prob: Callable[[np.ndarray], float],
        dim: int,
        spheres: list[InversionSphere],
        grad_log_prob: Callable[[np.ndarray], np.ndarray] | None = None,
        config: KaleidoscopeConfig | None = None,
    ) -> None:
        if not spheres:
            raise ValueError("Sphere dictionary must be non-empty.")
        self.log_prob = log_prob
        self.grad_log_prob = grad_log_prob
        self.dim = int(dim)
        self.spheres = list(spheres)
        self.config = config or KaleidoscopeConfig()
        if self.config.local_kernel == "hmc" and self.grad_log_prob is None:
            raise ValueError("grad_log_prob is required when local_kernel='hmc'.")

    def _invert_step(
        self,
        x: np.ndarray,
        lp_x: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, bool]:
        sphere = self.spheres[int(rng.integers(0, len(self.spheres)))]
        x_prop, log_jac, valid = kelvin_invert(
            x, sphere.center, sphere.radius, singularity_eps=self.config.singularity_eps
        )
        if not valid or not np.all(np.isfinite(x_prop)):
            return x, lp_x, False
        lp_prop = float(self.log_prob(x_prop))
        if not np.isfinite(lp_prop):
            return x, lp_x, False
        log_alpha = lp_prop - lp_x + log_jac
        if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
            return x_prop, lp_prop, True
        return x, lp_x, False

    def _local_rwm_step(
        self,
        x: np.ndarray,
        lp_x: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, bool]:
        x_prop = x + rng.normal(0.0, self.config.rwm_scale, size=self.dim)
        lp_prop = float(self.log_prob(x_prop))
        if not np.isfinite(lp_prop):
            return x, lp_x, False
        log_alpha = lp_prop - lp_x
        if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
            return x_prop, lp_prop, True
        return x, lp_x, False

    def _local_hmc_step(
        self,
        x: np.ndarray,
        lp_x: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, bool]:
        assert self.grad_log_prob is not None
        eps = self.config.hmc_step_size
        n_steps = self.config.hmc_n_steps
        p0 = rng.standard_normal(self.dim)
        q = x.copy()
        p = p0.copy()
        g = np.asarray(self.grad_log_prob(q), dtype=np.float64)
        p = p + 0.5 * eps * g
        for step_i in range(n_steps):
            q = q + eps * p
            if not np.all(np.isfinite(q)):
                return x, lp_x, False
            g = np.asarray(self.grad_log_prob(q), dtype=np.float64)
            if not np.all(np.isfinite(g)):
                return x, lp_x, False
            if step_i < n_steps - 1:
                p = p + eps * g
        p = p + 0.5 * eps * g

        lp_prop = float(self.log_prob(q))
        if not np.isfinite(lp_prop):
            return x, lp_x, False
        h0 = -lp_x + 0.5 * float(np.dot(p0, p0))
        h1 = -lp_prop + 0.5 * float(np.dot(p, p))
        log_alpha = h0 - h1
        if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
            return q, lp_prop, True
        return x, lp_x, False

    def sample(
        self,
        x_init: np.ndarray,
        n_samples: int,
        burn_in: int = 300,
        seed: int = 0,
    ) -> KaleidoscopeResult:
        """Run the kaleidoscope MCMC chain."""
        rng = np.random.default_rng(seed)
        x = np.array(x_init, dtype=np.float64, copy=True)
        lp_x = float(self.log_prob(x))

        samples = np.empty((n_samples, self.dim), dtype=np.float64)
        n_inv_prop = n_inv_acc = 0
        n_loc_prop = n_loc_acc = 0

        for step_idx in range(burn_in + n_samples):
            do_invert = rng.random() < self.config.p_invert
            if do_invert:
                x, lp_x, acc = self._invert_step(x, lp_x, rng)
                if step_idx >= burn_in:
                    n_inv_prop += 1
                    n_inv_acc += int(acc)
            else:
                if self.config.local_kernel == "hmc":
                    x, lp_x, acc = self._local_hmc_step(x, lp_x, rng)
                else:
                    x, lp_x, acc = self._local_rwm_step(x, lp_x, rng)
                if step_idx >= burn_in:
                    n_loc_prop += 1
                    n_loc_acc += int(acc)
            if step_idx >= burn_in:
                samples[step_idx - burn_in] = x

        return KaleidoscopeResult(
            samples=samples,
            invert_accept_rate=n_inv_acc / max(1, n_inv_prop),
            local_accept_rate=n_loc_acc / max(1, n_loc_prop),
            n_invert_proposals=n_inv_prop,
            n_invert_accepted=n_inv_acc,
            n_local_proposals=n_loc_prop,
            n_local_accepted=n_loc_acc,
        )


# ---------------------------------------------------------------------------
# Standard Atlas 2D targets + high-dim funnel helper
# ---------------------------------------------------------------------------


def log_prob_banana_2d(q: np.ndarray) -> float:
    x, y = float(q[0]), float(q[1])
    u = y - 0.45 * (x * x - 1.0)
    return -0.5 * (x / 1.6) ** 2 - 0.5 * (u / 0.35) ** 2


def grad_log_prob_banana_2d(q: np.ndarray) -> np.ndarray:
    x, y = float(q[0]), float(q[1])
    u = y - 0.45 * (x * x - 1.0)
    is2 = 1.0 / (0.35 * 0.35)
    return np.array([-x / (1.6 * 1.6) + u * is2 * 0.9 * x, -u * is2], dtype=np.float64)


def log_prob_funnel_nd(q: np.ndarray, sig_y: float = 1.35) -> float:
    # Last coordinate q[-1] is log-scale y (matching Atlas 2D convention [x, y])
    y = float(q[-1])
    if y < -25.0 or y > 25.0:
        return -np.inf
    x = q[:-1]
    d_x = x.shape[0]
    return float(-0.5 * (y / sig_y) ** 2 - 0.5 * d_x * y - 0.5 * np.dot(x, x) * np.exp(-y))


def log_prob_four_modes_2d(q: np.ndarray) -> float:
    x, y = float(q[0]), float(q[1])
    modes = (
        (-2.5, -2.2, 0.42, 0.30),
        (2.5, -2.0, 0.42, 0.25),
        (2.4, 2.3, 0.42, 0.25),
        (-2.2, 2.5, 0.45, 0.20),
    )
    vals = [
        np.log(w / (s * s)) - 0.5 * ((x - mx) ** 2 + (y - my) ** 2) / (s * s)
        for mx, my, s, w in modes
    ]
    m = max(vals)
    return float(m + np.log(sum(np.exp(v - m) for v in vals)))
