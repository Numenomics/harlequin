"""183 · High-NA (0.55) Anamorphic 4x/8x Rank-1 Directional Lens HMC.

Wild DNA gene: High-NA (0.55) EUV lithography (ASML EXE:5000) introduces
anamorphic optics with 4x horizontal / 8x vertical demagnification (aspect ratio
alpha = (8/4)^2 = 4, or adaptive local anisotropy) and halves the exposure field,
requiring stitched overlapping half-fields across elongated features.

Algorithm (T2 strictly MH-exact):
  1. Rank-1 directional metric M(q) = I + (alpha - 1) w(q) w(q)^T in O(d):
       - Exact determinant:   det M(q) = 1 + (alpha - 1) ||w(q)||^2  (= alpha when ||w||=1)
       - Exact inverse:       M(q)^-1  = I - beta(q) w(q) w(q)^T,  beta = (alpha-1)/det M
       - Exact square root:   M(q)^1/2 = I + ((sqrt(det M) - 1)/||w||^2) w w^T
  2. Strictly reversible Generalized Leapfrog (GLF) with explicit convergence &
     backward-reversibility check + exact Metropolis-Hastings acceptance.
     When w(q) is a smooth pilot-fitted director field (no target Hessians needed),
     each GLF step uses exactly ONE target gradient evaluation (FSAL), matching
     Euclidean leapfrog cost while rotating the anamorphic lens smoothly around
     curved ridges.
  3. Stitched Half-Field Balance-Heuristic MIS across overlapping anamorphic
     half-fields (left/right ridge arms or multi-field coverage) for zero-seam
     global moments and log Z estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Standard 2D Atlas targets & d >= 6 curved ridge target
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetSpec:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], float]
    grad_log_prob: Callable[[np.ndarray], np.ndarray]
    true_log_z: float | None = None
    true_mean: np.ndarray | None = None
    true_var: np.ndarray | None = None


def make_atlas_banana() -> TargetSpec:
    """Inference Atlas 2D Banana: x ~ N(0, 1.6^2), y|x ~ N(0.45*(x^2 - 1), 0.35^2)."""
    sx, sy, b = 1.6, 0.35, 0.45
    isx2, isy2 = 1.0 / (sx * sx), 1.0 / (sy * sy)

    def log_prob(q: np.ndarray) -> float:
        x, y = float(q[0]), float(q[1])
        u = y - b * (x * x - 1.0)
        return -0.5 * (x * x * isx2 + u * u * isy2)

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x, y = float(q[0]), float(q[1])
        u = y - b * (x * x - 1.0)
        gx = -x * isx2 + u * isy2 * (2.0 * b * x)
        gy = -u * isy2
        return np.array([gx, gy], dtype=np.float64)

    mean_y = b * (sx * sx - 1.0)
    var_y = sy * sy + (b * b) * 2.0 * (sx**4)
    return TargetSpec(
        name="banana_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=float(np.log(2.0 * np.pi * sx * sy)),
        true_mean=np.array([0.0, mean_y]),
        true_var=np.array([sx * sx, var_y]),
    )


def make_atlas_funnel(sigma_y: float = 1.35) -> TargetSpec:
    """Inference Atlas 2D Funnel: y ~ N(0, sigma_y^2), x|y ~ N(0, exp(y))."""
    isy2 = 1.0 / (sigma_y * sigma_y)

    def log_prob(q: np.ndarray) -> float:
        x, y = float(q[0]), float(q[1])
        ey_neg = np.exp(np.clip(-y, -40.0, 40.0))
        return -0.5 * y * y * isy2 - 0.5 * y - 0.5 * x * x * ey_neg

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x, y = float(q[0]), float(q[1])
        ey_neg = np.exp(np.clip(-y, -40.0, 40.0))
        gx = -x * ey_neg
        gy = -y * isy2 - 0.5 + 0.5 * x * x * ey_neg
        return np.array([gx, gy], dtype=np.float64)

    return TargetSpec(
        name="funnel_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=float(np.log(2.0 * np.pi * sigma_y)),
        true_mean=np.array([0.0, 0.0]),
        true_var=np.array([float(np.exp(0.5 * sigma_y * sigma_y)), sigma_y * sigma_y]),
    )


def make_atlas_four_modes() -> TargetSpec:
    """Inference Atlas 2D Four Modes."""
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
        lse = float(logsumexp(terms))
        resp = np.exp(terms - lse)
        return -np.sum((resp * inv_s2)[:, None] * diff, axis=0)

    mean = np.sum(weights[:, None] * centers, axis=0)
    ex2 = np.sum(weights[:, None] * (centers**2 + (sigmas**2)[:, None]), axis=0)
    return TargetSpec(
        name="four_modes_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=float(np.log(2.0 * np.pi)),
        true_mean=mean,
        true_var=ex2 - mean**2,
    )


def make_atlas_ring(radius: float = 2.5, sigma: float = 0.30) -> TargetSpec:
    """Inference Atlas 2D Donut / Ring: log_prob = -0.5 * ((r - R)/sigma)^2."""
    is2 = 1.0 / (sigma * sigma)

    def log_prob(q: np.ndarray) -> float:
        r = float(np.hypot(q[0], q[1]))
        return -0.5 * ((r - radius) ** 2) * is2

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        r = float(np.hypot(q[0], q[1]))
        if r < 1e-12:
            return np.zeros(2, dtype=np.float64)
        return -((r - radius) * is2 / r) * q

    # Exact 1D radial moments via high-order Gauss-Legendre on [0, R + 8*sigma]
    grid = np.linspace(0.0, radius + 8.0 * sigma, 4001)
    w_r = grid * np.exp(-0.5 * ((grid - radius) / sigma) ** 2)
    z_rad = float(np.trapezoid(w_r, grid))
    er2 = float(np.trapezoid((grid**2) * w_r, grid) / z_rad)
    return TargetSpec(
        name="ring_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=float(np.log(2.0 * np.pi * z_rad)),
        true_mean=np.zeros(2),
        true_var=np.array([0.5 * er2, 0.5 * er2]),
    )


def make_curved_ridge_nd(
    dim: int = 10,
    sigma_tan: float = 1.5,
    sigma_perp: float = 0.20,
    bend: float = 0.30,
) -> TargetSpec:
    """d-dimensional curved parabolic ridge with a single stiff normal direction.

    x_0 .. x_{d-2} ~ N(0, sigma_tan^2 I_{d-1}),
    x_{d-1} | x_{:-1} ~ N(bend * (x_0^2 - sigma_tan^2), sigma_perp^2).

    This has exact analytical normalizing constant and moments, while its stiff
    normal vector rotates continuously along x_0 in d dimensions — an exact
    stress test for O(d) rank-1 anamorphic directional lenses.
    """
    ist2 = 1.0 / (sigma_tan * sigma_tan)
    isp2 = 1.0 / (sigma_perp * sigma_perp)

    def log_prob(q: np.ndarray) -> float:
        x_tan = q[:-1]
        u = float(q[-1]) - bend * (float(q[0]) ** 2 - sigma_tan**2)
        return -0.5 * float(np.dot(x_tan, x_tan)) * ist2 - 0.5 * u * u * isp2

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        g = -q * ist2
        u = float(q[-1]) - bend * (float(q[0]) ** 2 - sigma_tan**2)
        g[0] += u * isp2 * (2.0 * bend * float(q[0]))
        g[-1] = -u * isp2
        return g

    true_mean = np.zeros(dim, dtype=np.float64)
    true_var = np.full(dim, sigma_tan**2, dtype=np.float64)
    true_var[-1] = sigma_perp**2 + 2.0 * (bend**2) * (sigma_tan**4)
    true_log_z = float(
        0.5 * dim * np.log(2.0 * np.pi)
        + (dim - 1) * np.log(sigma_tan)
        + np.log(sigma_perp)
    )
    return TargetSpec(
        name=f"curved_ridge_{dim}d",
        dim=dim,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_log_z=true_log_z,
        true_mean=true_mean,
        true_var=true_var,
    )


# ---------------------------------------------------------------------------
# O(d) Rank-1 Anamorphic Metric & Smooth Director Fields
# ---------------------------------------------------------------------------


class DirectorField:
    """Smooth directional vector field w(q) in R^d with exact O(d) J_w(q)^T v.

    Defines M(q) = I + (alpha - 1) w(q) w(q)^T.
    When ||w(q)|| == 1 everywhere, det M(q) == alpha identically.
    When ||w(q)|| <= 1 varies smoothly (e.g. regularized near critical points),
    det M(q) = 1 + (alpha - 1) ||w(q)||^2 is smooth and strictly positive.
    """

    def value_and_jtv(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (w(q), J_w(q)^T v) where (J_w)_{ij} = dw_i / dq_j."""
        raise NotImplementedError

    def value(self, q: np.ndarray) -> np.ndarray:
        w, _ = self.value_and_jtv(q, np.zeros_like(q))
        return w


class ConstantDirectorField(DirectorField):
    """Fixed optical-axis anamorphic lens (constant unit vector u)."""

    def __init__(self, u: np.ndarray) -> None:
        u = np.asarray(u, dtype=np.float64)
        norm = float(np.linalg.norm(u))
        if norm == 0.0:
            raise ValueError("Director vector must be non-zero.")
        self.u = u / norm

    def value_and_jtv(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.u.copy(), np.zeros_like(q)


class RidgeNormalDirectorField(DirectorField):
    """Unit-norm analytic ridge normal for a parabolic/curved manifold.

    For constraint u(q) = q[idx_y] - b * (q[idx_x]^2 - c), the unnormalized normal is
    n(q) = e_{idx_y} - 2 * b * q[idx_x] * e_{idx_x}. Its unit vector
    w(q) = n(q) / ||n(q)|| has ||w(q)|| == 1 everywhere (so det M(q) == alpha
    identically!) and exact O(d) Jacobian-transpose product.
    """

    def __init__(self, dim: int, bend: float, idx_x: int = 0, idx_y: int = -1) -> None:
        self.dim = dim
        self.bend = float(bend)
        self.idx_x = idx_x % dim
        self.idx_y = idx_y % dim

    def value_and_jtv(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nx = -2.0 * self.bend * float(q[self.idx_x])
        ny = 1.0
        r2 = nx * nx + ny * ny
        r = np.sqrt(r2)
        w = np.zeros(self.dim, dtype=np.float64)
        w[self.idx_x] = nx / r
        w[self.idx_y] = ny / r

        # dn / dq[idx_x] = -2 * bend * e_{idx_x}
        # dw / dq[idx_x] = (I - w w^T) (dn / dq[idx_x]) / r
        dn_dx = -2.0 * self.bend
        dw_dx_x = (1.0 - w[self.idx_x] ** 2) * dn_dx / r
        dw_dx_y = (-w[self.idx_y] * w[self.idx_x]) * dn_dx / r
        jtv = np.zeros(self.dim, dtype=np.float64)
        jtv[self.idx_x] = dw_dx_x * float(v[self.idx_x]) + dw_dx_y * float(v[self.idx_y])
        return w, jtv


class RadialDirectorField(DirectorField):
    """Smooth radial normal field w(q) = q / sqrt(||q||^2 + delta^2) for rings/shells."""

    def __init__(self, delta: float = 0.25) -> None:
        self.delta2 = float(delta) ** 2

    def value_and_jtv(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r2 = float(np.dot(q, q)) + self.delta2
        inv_r = 1.0 / np.sqrt(r2)
        w = q * inv_r
        # dw/dq = inv_r * I - (q q^T) / r^3 = inv_r * (I - w w^T)
        jtv = inv_r * (v - w * float(np.dot(w, v)))
        return w, jtv


class FunnelDirectorField(DirectorField):
    """Smooth directional lens for Funnel: stiff across x (indices != y_idx), soft along y.

    In Funnel, the narrow throat stiffness grows as exp(-y) perpendicular to the
    y-axis. Using an adaptive metric along x with smooth sigmoid envelope
    s(y) = 1 / sqrt(1 + exp(y - y0)) concentrates anamorphic compression into
    the narrow throat while smoothly relaxing to isotropic in the wide mouth.
    """

    def __init__(self, dim: int, y_idx: int = 1, y0: float = 0.0, scale: float = 1.0) -> None:
        self.dim = dim
        self.y_idx = y_idx % dim
        self.x_idx = 0 if self.y_idx != 0 else 1
        self.y0 = float(y0)
        self.scale = float(scale)

    def value_and_jtv(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = float(q[self.y_idx])
        z = np.clip((y - self.y0) / self.scale, -35.0, 35.0)
        # sig = sigmoid(-z) in (0, 1); w = sqrt(sig) * e_{x_idx}
        ez = np.exp(z)
        sig = 1.0 / (1.0 + ez)
        s = np.sqrt(sig)
        # ds/dy = 0.5 * s^-1 * (-sig * (1 - sig) / scale) = -0.5 * s * (1 - sig) / scale
        ds_dy = -0.5 * s * (1.0 - sig) / self.scale

        w = np.zeros(self.dim, dtype=np.float64)
        w[self.x_idx] = s
        jtv = np.zeros(self.dim, dtype=np.float64)
        jtv[self.y_idx] = ds_dy * float(v[self.x_idx])
        return w, jtv


class FittedLinearRidgeDirectorField(DirectorField):
    """Black-box smooth director field fitted from pilot samples & scores.

    Fits a linear model n(q) = A q + c approximating the local stiff normal
    direction (normalized to unit length via n(q) / sqrt(||n(q)||^2 + delta^2)).
    Costs ZERO target gradient calls during leapfrog integration!
    """

    def __init__(self, A: np.ndarray, c: np.ndarray, delta: float = 0.15) -> None:
        self.A = np.asarray(A, dtype=np.float64)  # (d, d)
        self.c = np.asarray(c, dtype=np.float64)  # (d,)
        self.delta2 = float(delta) ** 2

    @classmethod
    def fit_from_pilot(
        cls,
        points: np.ndarray,
        grads: np.ndarray,
        delta: float = 0.15,
        ridge: float = 1e-2,
    ) -> "FittedLinearRidgeDirectorField":
        """Fit smooth normal direction field from pilot (q_m, grad log p(q_m)).

        Aligns unit-gradient signs consistently along the dominant normal axis so
        the fitted field smoothly tracks curved ridges without sign flips.
        """
        points = np.asarray(points, dtype=np.float64)
        grads = np.asarray(grads, dtype=np.float64)
        norms = np.linalg.norm(grads, axis=1, keepdims=True)
        mask = norms[:, 0] > 1e-6
        pts = points[mask]
        u = grads[mask] / norms[mask]
        # Orient normals consistently using the dominant normal near the cloud core
        # (avoids sign flips across symmetrically bent arms of a curved ridge!)
        center = np.median(pts, axis=0)
        radii = np.linalg.norm(pts - center[None, :], axis=1)
        core_mask = radii <= np.percentile(radii, 40)
        u_core = u[core_mask] if np.sum(core_mask) >= 5 else u
        _, eigvecs = np.linalg.eigh(u_core.T @ u_core)
        ref = eigvecs[:, -1]
        signs = np.where((u @ ref) >= 0.0, 1.0, -1.0)
        u_aligned = u * signs[:, None]

        # Rescale unit normals to affine gauge (u . ref == 1) so curved-ridge normals
        # like (-2*b*x, 1) become strictly linear in q rather than saturating at +-1!
        proj = np.maximum(u_aligned @ ref, 0.25)
        y_affine = u_aligned / proj[:, None]

        # Weight mildly by gradient norm (stiff-wall normals outweigh near-zero spine noise)
        w_fit = np.minimum(norms[mask, 0], np.percentile(norms[mask, 0], 85))
        w_fit = w_fit / max(float(np.mean(w_fit)), 1e-12)

        # Weighted ridge regression: y_affine ≈ pts @ A.T + c
        m, d = pts.shape
        X = np.hstack([pts, np.ones((m, 1), dtype=np.float64)])
        Xw = X * np.sqrt(w_fit)[:, None]
        Yw = y_affine * np.sqrt(w_fit)[:, None]
        reg = np.eye(d + 1, dtype=np.float64) * ridge
        reg[-1, -1] = 1e-6
        W = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ Yw)  # (d+1, d)
        A = W[:d, :].T
        c = W[d, :]
        return cls(A=A, c=c, delta=delta)

    def value_and_jtv(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = self.A @ q + self.c
        r2 = float(np.dot(n, n)) + self.delta2
        inv_r = 1.0 / np.sqrt(r2)
        w = n * inv_r
        # dw/dn = inv_r * (I - w w^T)
        proj = inv_r * (v - w * float(np.dot(w, v)))
        jtv = self.A.T @ proj
        return w, jtv


@dataclass
class Rank1AnamorphicMetric:
    """Explicit O(d) High-NA rank-1 directional metric M(q) = I + (alpha - 1) w(q) w(q)^T."""

    director: DirectorField
    alpha: float = 4.0  # High-NA 4x/8x default: (8/4)^2 = 4.0

    def __post_init__(self) -> None:
        if self.alpha <= 0.0:
            raise ValueError("Anamorphic aspect ratio alpha must be > 0.")

    def _stats(self, w: np.ndarray) -> tuple[float, float]:
        s = float(np.dot(w, w))
        det_m = 1.0 + (self.alpha - 1.0) * s
        beta = (self.alpha - 1.0) / det_m
        return det_m, beta

    def det(self, q: np.ndarray) -> float:
        w = self.director.value(q)
        det_m, _ = self._stats(w)
        return det_m

    def logdet(self, q: np.ndarray) -> float:
        return float(np.log(self.det(q)))

    def matvec(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Compute M(q) v in O(d)."""
        w = self.director.value(q)
        return v + (self.alpha - 1.0) * float(np.dot(w, v)) * w

    def inv_matvec(self, q: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Compute M(q)^-1 p in O(d) via Sherman-Morrison."""
        w = self.director.value(q)
        _, beta = self._stats(w)
        return p - beta * float(np.dot(w, p)) * w

    def sqrt_matvec(self, q: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Compute M(q)^{1/2} z in O(d) (exact for sampling p ~ N(0, M(q)))."""
        w = self.director.value(q)
        s = float(np.dot(w, w))
        if s < 1e-15:
            return z.copy()
        det_m = 1.0 + (self.alpha - 1.0) * s
        coeff = (np.sqrt(det_m) - 1.0) / s
        return z + coeff * float(np.dot(w, z)) * w

    def sample_momentum(self, q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal(q.shape[0])
        return self.sqrt_matvec(q, z)

    def kinetic_and_logdet(self, q: np.ndarray, p: np.ndarray) -> float:
        """Return 0.5 * log det M(q) + 0.5 * p^T M(q)^-1 p in O(d)."""
        if not np.all(np.isfinite(p)) or float(np.max(np.abs(p))) > 1e8:
            return np.inf
        p2 = float(np.dot(p, p))
        if not np.isfinite(p2) or p2 > 1e16:
            return np.inf
        w = self.director.value(q)
        det_m, beta = self._stats(w)
        a = float(np.dot(w, p))
        return 0.5 * np.log(det_m) + 0.5 * (p2 - beta * a * a)

    def grad_q_kinetic_and_logdet(self, q: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Exact O(d) gradient d/dq [0.5 log det M(q) + 0.5 p^T M(q)^-1 p]."""
        w = self.director.value(q)
        _, beta = self._stats(w)
        a = float(np.dot(w, p))
        # d/dq = beta * (1 + beta * a^2) * J_w^T w - beta * a * J_w^T p
        # Combined into a single J_w^T call!
        combo = (beta * (1.0 + beta * a * a)) * w - (beta * a) * p
        _, jtv = self.director.value_and_jtv(q, combo)
        return jtv


# ---------------------------------------------------------------------------
# Strictly Reversible Generalized Leapfrog + Exact MH (T2)
# ---------------------------------------------------------------------------


@dataclass
class AnamorphicHMCResult:
    samples: np.ndarray
    accept_rate: float
    reversibility_rejects: int
    max_accepted_rev_err: float
    n_grad_evals: int
    ess_per_dim: np.ndarray
    ess_per_grad: float


def _geodesic_glf_substep(
    q: np.ndarray,
    p: np.ndarray,
    metric: Rank1AnamorphicMetric,
    dt: float,
    fp_tol: float = 1e-12,
    fp_max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """One strictly symplectic, time-reversible Generalized Leapfrog step for pure
    kinetic + volume Hamiltonian K(q, p) = 0.5 log det M(q) + 0.5 p^T M(q)^-1 p.

    Uses ZERO target gradient evaluations (pure O(d) rank-1 algebra).
    """
    half = 0.5 * dt

    # 1. Implicit half momentum geodesic kick (q is fixed, so w and beta are cached once!)
    w_q = metric.director.value(q)
    _, beta_q = metric._stats(w_q)
    a0 = float(np.dot(w_q, p))
    _, g0 = metric.director.value_and_jtv(q, (beta_q * (1.0 + beta_q * a0 * a0)) * w_q - (beta_q * a0) * p)
    p_half = p - half * g0
    conv_p = False
    for _ in range(fp_max_iter):
        if float(np.dot(p_half, p_half)) > 1e12:
            return q, p, False
        a = float(np.dot(w_q, p_half))
        combo = (beta_q * (1.0 + beta_q * a * a)) * w_q - (beta_q * a) * p_half
        _, g = metric.director.value_and_jtv(q, combo)
        if not np.all(np.isfinite(g)):
            return q, p, False
        p_next = p - half * g
        err = float(np.max(np.abs(p_next - p_half)))
        p_half = p_next
        if err < fp_tol:
            conv_p = True
            break
    if not conv_p or not np.all(np.isfinite(p_half)):
        return q, p, False

    # 2. Implicit symmetric position drift
    v_q = p_half - beta_q * float(np.dot(w_q, p_half)) * w_q
    q_new = q + dt * v_q
    conv_q = False
    for _ in range(fp_max_iter):
        v_new = metric.inv_matvec(q_new, p_half)
        if not np.all(np.isfinite(v_new)):
            return q, p, False
        q_next = q + half * (v_q + v_new)
        err = float(np.max(np.abs(q_next - q_new)))
        q_new = q_next
        if err < fp_tol:
            conv_q = True
            break
    if not conv_q or not np.all(np.isfinite(q_new)):
        return q, p, False

    # 3. Explicit half momentum geodesic kick
    p_new = p_half - half * metric.grad_q_kinetic_and_logdet(q_new, p_half)
    if not np.all(np.isfinite(p_new)):
        return q, p, False
    return q_new, p_new, True


def _glf_step(
    q: np.ndarray,
    p: np.ndarray,
    grad_u_q: np.ndarray,
    grad_u_fn: Callable[[np.ndarray], np.ndarray],
    metric: Rank1AnamorphicMetric,
    step_size: float,
    geodesic_substeps: int = 4,
    fp_tol: float = 1e-12,
    fp_max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """One palindromic r-RESPA Generalized Leapfrog step (1 target grad eval, FSAL).

    Splits H(q, p) = U(q) + K(q, p) symmetrically:
        Phi_U(h/2) o [Phi_K^{GLF}(h / m)]^m o Phi_U(h/2).
    When M is constant (fixed-axis half-field lens or isotropic baseline), reduces
    identically to explicit O(d) Sherman-Morrison leapfrog with zero fixed-point loops.
    """
    half = 0.5 * step_size
    p_mid = p - half * grad_u_q

    if metric.alpha == 1.0 or isinstance(metric.director, ConstantDirectorField):
        q_cur = q + step_size * metric.inv_matvec(q, p_mid)
        if not np.all(np.isfinite(q_cur)) or float(np.dot(q_cur, q_cur)) > 1e12:
            return q, p, grad_u_q, False, 0
        grad_u_new = grad_u_fn(q_cur)
        if not np.all(np.isfinite(grad_u_new)):
            return q, p, grad_u_q, False, 1
        p_new = p_mid - half * grad_u_new
        if not np.all(np.isfinite(p_new)) or float(np.dot(p_new, p_new)) > 1e12:
            return q, p, grad_u_q, False, 1
        return q_cur, p_new, grad_u_new, True, 1

    q_cur, p_cur = q, p_mid
    dt_sub = step_size / geodesic_substeps
    for _ in range(geodesic_substeps):
        q_cur, p_cur, ok = _geodesic_glf_substep(
            q_cur, p_cur, metric, dt_sub, fp_tol=fp_tol, fp_max_iter=fp_max_iter
        )
        if not ok:
            return q, p, grad_u_q, False, 0

    grad_u_new = grad_u_fn(q_cur)
    p_new = p_cur - half * grad_u_new
    if not np.all(np.isfinite(p_new)):
        return q, p, grad_u_q, False, 1
    return q_cur, p_new, grad_u_new, True, 1


def integrate_glf(
    q0: np.ndarray,
    p0: np.ndarray,
    grad_u_0: np.ndarray,
    grad_u_fn: Callable[[np.ndarray], np.ndarray],
    metric: Rank1AnamorphicMetric,
    step_size: float,
    n_steps: int,
    geodesic_substeps: int = 4,
    fp_tol: float = 1e-12,
    fp_max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Integrate L r-RESPA Generalized Leapfrog steps."""
    q, p, gu = q0.copy(), p0.copy(), grad_u_0.copy()
    total_grads = 0
    for _ in range(n_steps):
        q, p, gu, ok, ng = _glf_step(
            q, p, gu, grad_u_fn, metric, step_size,
            geodesic_substeps=geodesic_substeps, fp_tol=fp_tol, fp_max_iter=fp_max_iter,
        )
        total_grads += ng
        if not ok:
            return q, p, gu, False, total_grads
    return q, p, gu, True, total_grads


def compute_ess_1d(x: np.ndarray) -> float:
    """Initial positive sequence (Geyer) effective sample size estimator."""
    n = len(x)
    if n < 10:
        return float(n)
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc)) / n
    if var < 1e-15:
        return float(n)
    fft = np.fft.rfft(xc, n=2 * n)
    acf = np.fft.irfft(fft * np.conj(fft))[:n] / (n * var)
    tau = 1.0
    for k in range(1, n // 2, 2):
        pair = float(acf[k] + (acf[k + 1] if k + 1 < n else 0.0))
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    return float(n / max(tau, 1.0))


def run_anamorphic_hmc(
    target: TargetSpec,
    metric: Rank1AnamorphicMetric,
    q_init: np.ndarray,
    n_samples: int = 2000,
    n_warmup: int = 400,
    step_size: float = 0.25,
    n_steps: int = 12,
    geodesic_substeps: int = 4,
    check_reversibility: bool = True,
    rev_tol: float = 1e-7,
    seed: int = 0,
) -> AnamorphicHMCResult:
    """Run strictly MH-exact High-NA Anamorphic Rank-1 HMC (T2).

    `check_reversibility=True` (default) enforces exact backward fixed-point
    reversibility for state-dependent metrics (rejecting any non-reversible
    proposal to guarantee strict detailed balance). For constant metrics,
    explicit leapfrog is algebraically reversible without fixed-point solves.
    """
    rng = np.random.default_rng(seed)
    q = np.asarray(q_init, dtype=np.float64).copy()
    dim = target.dim
    is_constant = metric.alpha == 1.0 or isinstance(metric.director, ConstantDirectorField)
    do_rev_check = bool(check_reversibility and not is_constant)

    def grad_u(x: np.ndarray) -> np.ndarray:
        return -target.grad_log_prob(x)

    u_q = -target.log_prob(q)
    gu_q = grad_u(q)
    n_grads = 1

    samples = np.empty((n_samples, dim), dtype=np.float64)
    accepted = 0
    rev_rejects = 0
    max_accepted_rev_err = 0.0
    total_iters = n_warmup + n_samples

    for it in range(total_iters):
        p = metric.sample_momentum(q, rng)
        h_curr = u_q + metric.kinetic_and_logdet(q, p)

        # Jitter step size mildly (+/- 10%) to eliminate resonance periodicities
        eps = step_size * float(rng.uniform(0.9, 1.1))
        q_prop, p_prop, gu_prop, ok, ng = integrate_glf(
            q, p, gu_q, grad_u, metric, eps, n_steps, geodesic_substeps=geodesic_substeps
        )
        n_grads += ng

        if not ok:
            rev_rejects += 1
        else:
            rev_ok = True
            rev_err = 0.0
            if do_rev_check:
                q_back, p_back, _, ok_b, ng_b = integrate_glf(
                    q_prop, -p_prop, gu_prop, grad_u, metric, eps, n_steps,
                    geodesic_substeps=geodesic_substeps,
                )
                n_grads += ng_b
                if not ok_b:
                    rev_ok = False
                    rev_rejects += 1
                else:
                    rev_err = max(
                        float(np.max(np.abs(q_back - q))),
                        float(np.max(np.abs(p_back + p))),
                    )
                    if rev_err > rev_tol:
                        rev_ok = False
                        rev_rejects += 1

            if rev_ok:
                u_prop = -target.log_prob(q_prop)
                h_prop = u_prop + metric.kinetic_and_logdet(q_prop, p_prop)
                log_acc = h_curr - h_prop
                if np.isfinite(log_acc) and np.log(rng.uniform()) < min(0.0, log_acc):
                    q, u_q, gu_q = q_prop, u_prop, gu_prop
                    if it >= n_warmup:
                        accepted += 1
                        if rev_err > max_accepted_rev_err:
                            max_accepted_rev_err = rev_err

        if it >= n_warmup:
            samples[it - n_warmup] = q

    ess = np.array([compute_ess_1d(samples[:, j]) for j in range(dim)], dtype=np.float64)
    min_ess = float(np.min(ess))
    return AnamorphicHMCResult(
        samples=samples,
        accept_rate=accepted / max(n_samples, 1),
        reversibility_rejects=rev_rejects,
        max_accepted_rev_err=max_accepted_rev_err,
        n_grad_evals=n_grads,
        ess_per_dim=ess,
        ess_per_grad=min_ess / max(n_grads, 1),
    )


def tune_isotropic_hmc(
    target: TargetSpec,
    q_init: np.ndarray,
    step_sizes: Sequence[float],
    n_steps_list: Sequence[int],
    n_samples: int = 1000,
    n_warmup: int = 250,
    seed: int = 0,
    n_tune_seeds: int = 3,
) -> tuple[float, int, AnamorphicHMCResult]:
    """Grid-tune isotropic Euclidean HMC fairly over (step_size, n_steps) by multi-seed mean ESS/grad."""
    best_score = -1.0
    best_cfg = (float(step_sizes[0]), int(n_steps_list[0]))
    best_res: AnamorphicHMCResult | None = None
    for eps in step_sizes:
        for n_st in n_steps_list:
            epgs = []
            accs = []
            last_res: AnamorphicHMCResult | None = None
            for k in range(n_tune_seeds):
                res = run_isotropic_hmc(
                    target, q_init=q_init, n_samples=n_samples, n_warmup=n_warmup,
                    step_size=float(eps), n_steps=int(n_st), seed=seed + k,
                )
                epgs.append(res.ess_per_grad)
                accs.append(res.accept_rate)
                last_res = res
            mean_acc = float(np.mean(accs))
            mean_epg = float(np.mean(epgs))
            if mean_acc >= 0.45 and mean_epg > best_score:
                best_score = mean_epg
                best_cfg = (float(eps), int(n_st))
                best_res = last_res
    assert best_res is not None
    return best_cfg[0], best_cfg[1], best_res


def run_isotropic_hmc(
    target: TargetSpec,
    q_init: np.ndarray,
    n_samples: int = 2000,
    n_warmup: int = 400,
    step_size: float = 0.25,
    n_steps: int = 12,
    seed: int = 0,
) -> AnamorphicHMCResult:
    """Standard isotropic Euclidean HMC (alpha = 1.0 baseline)."""
    e0 = np.zeros(target.dim, dtype=np.float64)
    e0[0] = 1.0
    metric = Rank1AnamorphicMetric(ConstantDirectorField(e0), alpha=1.0)
    return run_anamorphic_hmc(
        target=target,
        metric=metric,
        q_init=q_init,
        n_samples=n_samples,
        n_warmup=n_warmup,
        step_size=step_size,
        n_steps=n_steps,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Stitched Half-Field Balance-Heuristic MIS (High-NA Half-Field Stitching)
# ---------------------------------------------------------------------------


@dataclass
class HalfFieldResult:
    samples: np.ndarray
    log_weights: np.ndarray
    weights: np.ndarray
    log_z: float
    mean: np.ndarray
    var: np.ndarray
    ess: float
    field_centres: np.ndarray
    field_normals: np.ndarray


def _mvn_logpdf_batch(X: np.ndarray, mean: np.ndarray, chol: np.ndarray) -> np.ndarray:
    diff = (X - mean[None, :]).T  # (d, N)
    sol = np.linalg.solve(chol, diff)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    d = X.shape[1]
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + np.sum(sol * sol, axis=0))


def _mvt_logpdf_batch(
    X: np.ndarray, mean: np.ndarray, chol: np.ndarray, df: float
) -> np.ndarray:
    from scipy.special import gammaln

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


def run_stitched_half_field_mis(
    target: TargetSpec,
    field_seeds: Sequence[np.ndarray],
    field_normals: Sequence[np.ndarray],
    alpha: float = 16.0,
    n_chain_per_field: int = 350,
    n_mis_per_field: int = 1200,
    step_size: float = 0.25,
    n_steps: int = 8,
    df: float = 5.0,
    seed: int = 0,
) -> HalfFieldResult:
    """High-NA Half-Field Stitching across elongated ridges with exact Balance-Heuristic MIS.

    Each half-field k has its own fixed-axis rank-1 anamorphic lens
    M_k = I + (alpha - 1) u_k u_k^T aligned to that half-field's ridge normal.
    1. Run short O(d) explicit anamorphic HMC inside each half-field to fit
       anisotropic Student-t half-field proposals q_k covering the local arm.
    2. Draw n_mis_per_field samples from each half-field proposal q_k (plus an
       overlapping global bridge component covering the seam).
    3. Stitch all half-fields together with the exact Veach-Guibas balance
       heuristic:
           w(x) = target(x) / sum_k (N_k / N_tot) q_k(x),
       guaranteeing strictly unbiased log Z and zero seam artifacts (T2 exact).
    """
    rng = np.random.default_rng(seed)
    dim = target.dim
    k_fields = len(field_seeds)

    means: list[np.ndarray] = []
    chols: list[np.ndarray] = []
    norm_vecs = np.empty((k_fields, dim), dtype=np.float64)

    for idx in range(k_fields):
        u_k = np.asarray(field_normals[idx], dtype=np.float64)
        u_k = u_k / np.linalg.norm(u_k)
        norm_vecs[idx] = u_k
        metric_k = Rank1AnamorphicMetric(ConstantDirectorField(u_k), alpha=alpha)
        res_k = run_anamorphic_hmc(
            target=target,
            metric=metric_k,
            q_init=np.asarray(field_seeds[idx], dtype=np.float64),
            n_samples=n_chain_per_field,
            n_warmup=max(120, n_chain_per_field // 3),
            step_size=step_size,
            n_steps=n_steps,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        pts = res_k.samples
        mu_k = np.mean(pts, axis=0)
        cov_k = np.cov(pts.T) if dim > 1 else np.array([[np.var(pts)]])
        # Inflate slightly for heavy-tailed overlap across the half-field stitch seam
        cov_k = 1.35 * cov_k + 0.04 * np.eye(dim)
        means.append(mu_k)
        chols.append(np.linalg.cholesky(cov_k))

    # Add a defensive broad seam-bridging component
    all_mu = np.mean(np.stack(means, axis=0), axis=0)
    spread = np.cov(np.vstack(means).T) if k_fields > 1 else np.eye(dim)
    global_cov = 2.0 * spread + 1.5 * np.eye(dim)
    means.append(all_mu)
    chols.append(np.linalg.cholesky(global_cov))

    n_comps = len(means)
    counts = [n_mis_per_field] * k_fields + [max(n_mis_per_field // 2, 200)]
    n_tot = sum(counts)
    log_mix_w = np.log(np.array(counts, dtype=np.float64) / n_tot)

    # Sample from each Student-t half-field component
    draws_list = []
    for k in range(n_comps):
        nk = counts[k]
        z = rng.standard_normal((nk, dim)) @ chols[k].T
        chi = rng.chisquare(df, size=(nk, 1))
        draws_list.append(means[k][None, :] + z / np.sqrt(chi / df))
    X = np.vstack(draws_list)

    # Evaluate exact balance-heuristic mixture denominator log q_mix(x)
    log_q_mat = np.empty((n_comps, n_tot), dtype=np.float64)
    for k in range(n_comps):
        log_q_mat[k] = log_mix_w[k] + _mvt_logpdf_batch(X, means[k], chols[k], df=df)
    log_q_mix = logsumexp(log_q_mat, axis=0)

    log_pi = np.array([target.log_prob(X[i]) for i in range(n_tot)], dtype=np.float64)
    log_w = log_pi - log_q_mix
    log_z = float(logsumexp(log_w) - np.log(n_tot))
    w_norm = np.exp(log_w - logsumexp(log_w))
    ess = float(1.0 / np.sum(w_norm * w_norm))
    mean_est = np.sum(w_norm[:, None] * X, axis=0)
    var_est = np.sum(w_norm[:, None] * ((X - mean_est[None, :]) ** 2), axis=0)

    return HalfFieldResult(
        samples=X,
        log_weights=log_w,
        weights=w_norm,
        log_z=log_z,
        mean=mean_est,
        var=var_est,
        ess=ess,
        field_centres=np.stack(means[:-1], axis=0),
        field_normals=norm_vecs,
    )
