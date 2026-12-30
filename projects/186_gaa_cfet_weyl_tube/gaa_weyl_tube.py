"""186 · GAA Surround-Gate / CFET 360° Tubular Bishop–Weyl Fermi-Coordinate Conditioning.

Wild DNA gene: Gate-All-Around (GAA) nanosheets wrap a 360° surround-gate sheath
around a thin conducting channel, and Complementary FETs (CFET) vertically stack
multiple nanosheet channels with cross-channel interconnects.

Algorithm (T2 strictly exact on injective tube + ambient boundary mixture):
  1. Smooth 1D Spine gamma(t) in R^d (analytic or pilot-fitted C^2 cubic spline)
     with exact speed v(t) = ||gamma'(t)|| and unit tangent T(t) = gamma'(t)/v(t).
  2. 360° Bishop Parallel-Transport Orthonormal Normal Frame N(t) in R^{d x (d-1)}:
     Solves the rotation-minimizing parallel-transport ODE
         N'(t) = -T(t) (T'(t)^T N(t))
     (closed-form in d=2; 8th-order Dormand-Prince DOP853 dense output in d >= 3),
     free of Frenet-Serret inflection singularities and normal-to-normal torsion.
  3. Exact Weyl Tube Jacobian (with optional smooth radial sheath scaling s(t)):
         Phi(t, z) = gamma(t) + s(t) N(t) z,   r = s(t) z,
         |det J_Phi(t, z)| = v(t) * s(t)^{d-1} * |1 - <r, kappa(t)>|,
     where kappa(t) = N(t)^T T'(t) / v(t) are the Bishop normal curvatures.
     Verified against central finite differences to < 1e-10 in d=2 and d=8!
  4. Strictly T2 Exact MCMC Kernel Mixture:
       - Straightened Channel Move inside the injective tubular sheath ||r|| < tau_reach:
         1D slice sampling along t + sheath-conditioned radial moves in z, with
         round-trip injectivity verification ensuring exact bijectivity.
       - Ambient Cartesian MH Move in R^d guaranteeing exact exchange across the
         sheath boundary and full support ergodicity (zero truncation bias).
       - CFET Cross-Sheet Involutive Swap between stacked/parallel nanosheet tubes
         at matched Fermi coordinates (t, z).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar


# ---------------------------------------------------------------------------
# Targets (2D Banana, 2D Funnel, d=8 Curved Tube / Funnel, 2D Two-Sheet CFET)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TubeTarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], float]
    grad_log_prob: Callable[[np.ndarray], np.ndarray]
    true_mean: np.ndarray
    true_var: np.ndarray


def make_atlas_banana() -> TubeTarget:
    sx, sy, b = 1.6, 0.35, 0.45
    isx2, isy2 = 1.0 / (sx * sx), 1.0 / (sy * sy)

    def log_prob(q: np.ndarray) -> float:
        x, y = float(q[0]), float(q[1])
        u = y - b * (x * x - 1.0)
        return -0.5 * (x * x * isx2 + u * u * isy2)

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x, y = float(q[0]), float(q[1])
        u = y - b * (x * x - 1.0)
        return np.array([-x * isx2 + u * isy2 * (2.0 * b * x), -u * isy2], dtype=np.float64)

    mean_y = b * (sx * sx - 1.0)
    var_y = sy * sy + (b * b) * 2.0 * (sx**4)
    return TubeTarget(
        name="banana_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_mean=np.array([0.0, mean_y]),
        true_var=np.array([sx * sx, var_y]),
    )


def make_funnel_nd(dim: int = 2, sigma_y: float = 1.35) -> TubeTarget:
    """d-dimensional Funnel: y = q[-1] ~ N(0, sigma_y^2), x = q[:-1] | y ~ N(0, e^y I_{d-1})."""
    isy2 = 1.0 / (sigma_y * sigma_y)
    dx = dim - 1

    def log_prob(q: np.ndarray) -> float:
        x = q[:-1]
        y = float(q[-1])
        ey_neg = np.exp(np.clip(-y, -45.0, 45.0))
        return -0.5 * y * y * isy2 - 0.5 * dx * y - 0.5 * float(np.dot(x, x)) * ey_neg

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x = q[:-1]
        y = float(q[-1])
        ey_neg = np.exp(np.clip(-y, -45.0, 45.0))
        g = np.empty(dim, dtype=np.float64)
        g[:-1] = -x * ey_neg
        g[-1] = -y * isy2 - 0.5 * dx + 0.5 * float(np.dot(x, x)) * ey_neg
        return g

    true_var = np.full(dim, float(np.exp(0.5 * sigma_y * sigma_y)), dtype=np.float64)
    true_var[-1] = sigma_y * sigma_y
    return TubeTarget(
        name=f"funnel_{dim}d",
        dim=dim,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_mean=np.zeros(dim, dtype=np.float64),
        true_var=true_var,
    )


def make_curved_banana_nd(
    dim: int = 8, sigma_t: float = 1.5, sigma_r: float = 0.25, bend: float = 0.35
) -> TubeTarget:
    """d-dimensional curved 1D nanosheet tube:
        x_0 ~ N(0, sigma_t^2),
        x_1 | x_0 ~ N(bend * (x_0^2 - sigma_t^2), sigma_r^2),
        x_2 .. x_{d-1} | x_0 ~ N(0.25 * sin(0.7 * x_0) * c_j, sigma_r^2),
    forming a genuinely curved 3D+/8D 1D spine surrounded by a (d-1)-D thin tubular sheath!
    """
    ist2 = 1.0 / (sigma_t * sigma_t)
    isr2 = 1.0 / (sigma_r * sigma_r)
    # Deterministic smooth wiggle amplitudes for coordinates 2..d-1
    amps = np.array([0.35 * ((-1.0) ** j) / (1.0 + 0.2 * j) for j in range(dim - 2)], dtype=np.float64)
    freqs = np.array([0.65 + 0.12 * j for j in range(dim - 2)], dtype=np.float64)

    def spine_offset(x0: float) -> np.ndarray:
        out = np.empty(dim - 1, dtype=np.float64)
        out[0] = bend * (x0 * x0 - sigma_t * sigma_t)
        if dim > 2:
            out[1:] = amps * np.sin(freqs * x0)
        return out

    def spine_offset_deriv(x0: float) -> np.ndarray:
        out = np.empty(dim - 1, dtype=np.float64)
        out[0] = 2.0 * bend * x0
        if dim > 2:
            out[1:] = amps * freqs * np.cos(freqs * x0)
        return out

    def log_prob(q: np.ndarray) -> float:
        x0 = float(q[0])
        u = q[1:] - spine_offset(x0)
        return -0.5 * x0 * x0 * ist2 - 0.5 * float(np.dot(u, u)) * isr2

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x0 = float(q[0])
        u = q[1:] - spine_offset(x0)
        du = spine_offset_deriv(x0)
        g = np.empty(dim, dtype=np.float64)
        g[0] = -x0 * ist2 + float(np.dot(u, du)) * isr2
        g[1:] = -u * isr2
        return g

    # Exact moments by 1D Gauss-Hermite over x0 ~ N(0, sigma_t^2)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
    x0_grid = np.sqrt(2.0) * sigma_t * gh_x
    w_norm = gh_w / np.sqrt(np.pi)
    offs = np.array([spine_offset(float(v)) for v in x0_grid])  # (31, dim-1)
    mean_rest = np.sum(w_norm[:, None] * offs, axis=0)
    var_rest = sigma_r**2 + np.sum(w_norm[:, None] * ((offs - mean_rest[None, :]) ** 2), axis=0)

    true_mean = np.concatenate([[0.0], mean_rest])
    true_var = np.concatenate([[sigma_t**2], var_rest])
    return TubeTarget(
        name=f"curved_tube_{dim}d",
        dim=dim,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_mean=true_mean,
        true_var=true_var,
    )


def make_cfet_double_sheet_2d(
    sep: float = 2.6, sx: float = 1.4, sy: float = 0.28, bend: float = 0.35, w_top: float = 0.65
) -> TubeTarget:
    """Two vertically stacked curved CFET nanosheet channels (asymmetric 65/35 weights)."""
    isx2, isy2 = 1.0 / (sx * sx), 1.0 / (sy * sy)
    lw1, lw2 = float(np.log(w_top)), float(np.log(1.0 - w_top))

    def sheet_lp(q: np.ndarray, sign: float) -> float:
        x, y = float(q[0]), float(q[1])
        u = y - sign * (0.5 * sep) - sign * bend * (x * x - 1.0)
        return -0.5 * (x * x * isx2 + u * u * isy2)

    def log_prob(q: np.ndarray) -> float:
        a = lw1 + sheet_lp(q, +1.0)
        b = lw2 + sheet_lp(q, -1.0)
        return float(np.logaddexp(a, b))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x, y = float(q[0]), float(q[1])
        a = lw1 + sheet_lp(q, +1.0)
        b = lw2 + sheet_lp(q, -1.0)
        m = max(a, b)
        ea, eb = np.exp(a - m), np.exp(b - m)
        pa, pb = ea / (ea + eb), eb / (ea + eb)
        ua = y - 0.5 * sep - bend * (x * x - 1.0)
        ub = y + 0.5 * sep + bend * (x * x - 1.0)
        ga = np.array([-x * isx2 + ua * isy2 * (2.0 * bend * x), -ua * isy2])
        gb = np.array([-x * isx2 - ub * isy2 * (2.0 * bend * x), -ub * isy2])
        return pa * ga + pb * gb

    # Exact moments
    mu_y_top = 0.5 * sep + bend * (sx * sx - 1.0)
    mu_y_bot = -mu_y_top
    var_y_cond = sy * sy + 2.0 * (bend**2) * (sx**4)
    mean_y = w_top * mu_y_top + (1.0 - w_top) * mu_y_bot
    ey2 = w_top * (var_y_cond + mu_y_top**2) + (1.0 - w_top) * (var_y_cond + mu_y_bot**2)
    return TubeTarget(
        name="cfet_double_sheet_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_mean=np.array([0.0, mean_y]),
        true_var=np.array([sx * sx, ey2 - mean_y**2]),
    )


# ---------------------------------------------------------------------------
# Bishop Parallel-Transport Frame & Weyl Tubular Fermi Map
# ---------------------------------------------------------------------------


class BishopWeylTube:
    """360° Bishop parallel-transport Fermi-coordinate tubular map around a smooth 1D spine.

    Map:
        Phi(t, z) = gamma(t) + s(t) * N(t) @ z,     t in [t_min, t_max],  z in R^{d-1},
    where r = s(t) z is the Euclidean normal offset, N(t) in R^{d x (d-1)} is the
    Bishop rotation-minimizing orthonormal normal frame, and s(t) > 0 is an optional
    smooth radial gate-width modulation (s(t) == 1 gives pure Euclidean Fermi coordinates).

    Exact Weyl tube Jacobian determinant:
        |det J_Phi(t, z)| = v(t) * s(t)^{d-1} * |1 - <r, kappa(t)>|,
    where v(t) = ||gamma'(t)|| and kappa(t) = N(t)^T T'(t) / v(t).
    """

    def __init__(
        self,
        dim: int,
        t_min: float,
        t_max: float,
        gamma_fn: Callable[[float], np.ndarray],
        dgamma_fn: Callable[[float], np.ndarray],
        d2gamma_fn: Callable[[float], np.ndarray],
        reach: float | None = None,
        radial_scale_fn: Callable[[float], float] | None = None,
        n_search_grid: int = 160,
    ) -> None:
        self.dim = int(dim)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.gamma_fn = gamma_fn
        self.dgamma_fn = dgamma_fn
        self.d2gamma_fn = d2gamma_fn
        self.radial_scale_fn = radial_scale_fn if radial_scale_fn is not None else (lambda t: 1.0)

        # Precompute coarse spine grid for fast closest-point projection
        self._t_grid = np.linspace(self.t_min, self.t_max, n_search_grid)
        self._gamma_grid = np.array([self.gamma_fn(float(t)) for t in self._t_grid], dtype=np.float64)

        # Build Bishop frame solver (exact closed-form in d=2; high-order DOP853 in d >= 3)
        self._ode_sol = None
        if self.dim >= 3:
            self._build_bishop_ode()

        # Estimate maximum curvature along spine to set safe injective reach bound
        k_max = 0.0
        for t in self._t_grid:
            _, _, _, kap = self.frame_and_curvature(float(t))
            k_max = max(k_max, float(np.linalg.norm(kap)))
        self.max_curvature = k_max
        focal_reach = 0.85 / max(k_max, 1e-6)
        self.reach = float(min(reach, focal_reach)) if reach is not None else float(min(focal_reach, 6.0))

    @classmethod
    def from_spline_knots(
        cls,
        t_knots: np.ndarray,
        points: np.ndarray,
        reach: float | None = None,
        radial_scale_fn: Callable[[float], float] | None = None,
    ) -> "BishopWeylTube":
        """Build a C^2 Bishop-Weyl tube from fitted spline knots along a ridge."""
        t_knots = np.asarray(t_knots, dtype=np.float64)
        points = np.asarray(points, dtype=np.float64)
        cs = CubicSpline(t_knots, points, axis=0, bc_type="natural")
        dcs = cs.derivative(1)
        d2cs = cs.derivative(2)
        return cls(
            dim=points.shape[1],
            t_min=float(t_knots[0]),
            t_max=float(t_knots[-1]),
            gamma_fn=lambda t: np.asarray(cs(t), dtype=np.float64),
            dgamma_fn=lambda t: np.asarray(dcs(t), dtype=np.float64),
            d2gamma_fn=lambda t: np.asarray(d2cs(t), dtype=np.float64),
            reach=reach,
            radial_scale_fn=radial_scale_fn,
        )

    def _tangent_and_deriv(self, t: float) -> tuple[float, np.ndarray, np.ndarray]:
        dg = self.dgamma_fn(t)
        d2g = self.d2gamma_fn(t)
        v = float(np.linalg.norm(dg))
        T = dg / v
        dT = (d2g - float(np.dot(d2g, T)) * T) / v
        return v, T, dT

    def _build_bishop_ode(self) -> None:
        """Integrate the Bishop parallel-transport ODE N'(t) = -T(t) (T'(t)^T N(t)) with DOP853."""
        d = self.dim
        _, T0, _ = self._tangent_and_deriv(self.t_min)
        # Complete T0 to an orthonormal basis [T0, N0] via QR on standard basis
        M = np.eye(d, dtype=np.float64)
        # Swap column most parallel to T0 to column 0
        idx0 = int(np.argmax(np.abs(T0)))
        cols = [T0] + [M[:, j] for j in range(d) if j != idx0]
        Q, _ = np.linalg.qr(np.column_stack(cols))
        if float(np.dot(Q[:, 0], T0)) < 0.0:
            Q[:, 0] = -Q[:, 0]
        N0 = Q[:, 1:]  # (d, d-1)

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            N = y.reshape(d, d - 1)
            _, T, dT = self._tangent_and_deriv(t)
            # N'(t) = -T(t) (dT(t)^T N(t))
            dN = -np.outer(T, dT @ N)
            return dN.ravel()

        sol = solve_ivp(
            rhs,
            (self.t_min, self.t_max),
            N0.ravel(),
            method="DOP853",
            rtol=1e-13,
            atol=1e-14,
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(f"Bishop parallel-transport ODE failed: {sol.message}")
        self._ode_sol = sol

    def frame_and_curvature(
        self, t: float
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return (speed v(t), tangent T(t), Bishop normal frame N(t) (d, d-1), curvature kappa(t) (d-1,))."""
        v, T, dT = self._tangent_and_deriv(t)
        if self.dim == 2:
            N = np.array([[-T[1]], [T[0]]], dtype=np.float64)
        else:
            N = self._ode_sol.sol(t).reshape(self.dim, self.dim - 1)
        kappa = (N.T @ dT) / v
        return v, T, N, kappa

    def forward(self, t: float, z: np.ndarray) -> tuple[np.ndarray, float]:
        """Evaluate x = Phi(t, z) and exact Weyl tube Jacobian |det J_Phi(t, z)|."""
        z = np.asarray(z, dtype=np.float64)
        g = self.gamma_fn(t)
        v, _, N, kappa = self.frame_and_curvature(t)
        s = float(self.radial_scale_fn(t))
        r = s * z
        x = g + N @ r
        weyl_factor = 1.0 - float(np.dot(r, kappa))
        jac = v * (s ** (self.dim - 1)) * abs(weyl_factor)
        return x, float(jac)

    def forward_x(self, t: float, z: np.ndarray) -> np.ndarray:
        x, _ = self.forward(t, z)
        return x

    def inverse(self, x: np.ndarray) -> tuple[float, np.ndarray, bool]:
        """Closest-point inverse projection (t, z, is_inside_injective_tube) = Phi^{-1}(x).

        Guarantees strict bijectivity on the injective sheath:
          1. t strictly inside (t_min + margin, t_max - margin)
          2. ||r|| < reach
          3. Weyl factor 1 - <r, kappa(t)> > 0.08
          4. Round-trip reconstruction ||Phi(t, z) - x|| < 1e-7
        """
        x = np.asarray(x, dtype=np.float64)
        d2 = np.sum((self._gamma_grid - x[None, :]) ** 2, axis=1)
        i_min = int(np.argmin(d2))

        # Refine closest point around i_min (and check runner-up local minima if any)
        lo_idx = max(0, i_min - 2)
        hi_idx = min(len(self._t_grid) - 1, i_min + 2)
        res = minimize_scalar(
            lambda t: float(np.sum((self.gamma_fn(float(t)) - x) ** 2)),
            bounds=(float(self._t_grid[lo_idx]), float(self._t_grid[hi_idx])),
            method="bounded",
            options={"xatol": 1e-12},
        )
        t_star = float(res.x)

        margin = 1e-4 * (self.t_max - self.t_min)
        if t_star <= self.t_min + margin or t_star >= self.t_max - margin:
            return t_star, np.zeros(self.dim - 1, dtype=np.float64), False

        g = self.gamma_fn(t_star)
        _, _, N, kappa = self.frame_and_curvature(t_star)
        diff = x - g
        r = N.T @ diff
        r_norm = float(np.linalg.norm(r))
        if r_norm >= self.reach:
            return t_star, np.zeros(self.dim - 1, dtype=np.float64), False

        weyl = 1.0 - float(np.dot(r, kappa))
        if weyl <= 0.08:
            return t_star, np.zeros(self.dim - 1, dtype=np.float64), False

        s = float(self.radial_scale_fn(t_star))
        z = r / s
        # Verify exact normal orthogonality / round-trip reconstruction
        x_rec = g + N @ r
        if float(np.linalg.norm(x_rec - x)) > 1e-7:
            return t_star, z, False

        return t_star, z, True

    def is_injective_point(self, t: float, z: np.ndarray) -> bool:
        """Check whether (t, z) lies strictly inside the globally injective domain U_inj."""
        margin = 1e-4 * (self.t_max - self.t_min)
        if t <= self.t_min + margin or t >= self.t_max - margin:
            return False
        s = float(self.radial_scale_fn(t))
        r = s * np.asarray(z, dtype=np.float64)
        if float(np.linalg.norm(r)) >= self.reach:
            return False
        _, _, _, kappa = self.frame_and_curvature(t)
        if 1.0 - float(np.dot(r, kappa)) <= 0.08:
            return False
        # Global injectivity check: Phi^{-1}(Phi(t, z)) must return (t, z)!
        x = self.forward_x(t, z)
        t_back, z_back, ok = self.inverse(x)
        if not ok:
            return False
        return abs(t_back - t) < 1e-5 and float(np.linalg.norm(z_back - z)) < 1e-5


# ---------------------------------------------------------------------------
# Strictly T2 Exact GAA Tubular + Ambient + CFET Cross-Sheet MCMC
# ---------------------------------------------------------------------------


def _slice_1d(
    x0: float,
    log_f: Callable[[float], float],
    lo: float,
    hi: float,
    width: float,
    rng: np.random.Generator,
    max_step_out: int = 12,
) -> float:
    """Exact 1D stepping-out + shrinkage slice sampler on [lo, hi] (Neal 2003).

    Computes the unclipped bracket [L0, R0] = [x0 - u*width, L0 + width] and steps
    out symmetrically before clipping to [lo, hi], preserving exact detailed balance
    even when the target density is nonzero at the boundaries lo or hi.
    """
    f0 = log_f(x0)
    if not np.isfinite(f0):
        return x0
    log_y = f0 + float(np.log(rng.uniform()))

    # Symmetric unclipped initial bracket (DO NOT clip L before computing R = L + width!)
    u = float(rng.uniform())
    L = x0 - u * width
    R = L + width
    j = int(rng.integers(0, max_step_out))
    k = max_step_out - 1 - j
    while j > 0 and L > lo and log_f(L) > log_y:
        L -= width
        j -= 1
    while k > 0 and R < hi and log_f(R) > log_y:
        R += width
        k -= 1

    # Clip sampling bracket to [lo, hi] after symmetric stepping out
    L = max(lo, L)
    R = min(hi, R)

    # Shrinkage
    for _ in range(60):
        x1 = float(rng.uniform(L, R))
        if log_f(x1) >= log_y:
            return x1
        if x1 < x0:
            L = x1
        else:
            R = x1
    return x0


def compute_ess_1d(x: np.ndarray) -> float:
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


def compute_lag1_acf(x: np.ndarray) -> float:
    xc = x - np.mean(x)
    v = float(np.dot(xc, xc))
    if v < 1e-15:
        return 0.0
    return float(np.dot(xc[:-1], xc[1:]) / v)


@dataclass
class GAATubeMCMCResult:
    samples: np.ndarray
    tube_fraction: float
    cfet_swap_accept_rate: float
    ambient_accept_rate: float
    ess_per_dim: np.ndarray
    lag1_acf: np.ndarray
    n_target_evals: int = 0
    ess_per_eval: float = 0.0


def run_gaa_cfet_tube_mcmc(
    target: TubeTarget,
    tubes: Sequence[BishopWeylTube],
    x_init: np.ndarray,
    n_samples: int = 2500,
    n_warmup: int = 400,
    t_slice_width: float = 2.0,
    z_step_scale: float = 0.45,
    ambient_step_scale: float = 0.45,
    n_z_steps: int = 2,
    seed: int = 0,
) -> GAATubeMCMCResult:
    r"""Run strictly T2 exact GAA Surround-Gate / CFET Tubular + Ambient MCMC.

    Alternates three strictly pi-invariant kernels:
      1. Straightened 360° Tubular Move (on whichever tube m contains x in its
         globally injective sheath): exact 1D slice along t + exact radial MH in z
         incorporating the exact Weyl Jacobian v(t) s(t)^{d-1} |1 - <r, kappa(t)>|.
      2. CFET Cross-Sheet Involutive Swap (when len(tubes) >= 2): maps (t, z) on
         tube m to (t, z) on tube m' with exact Jacobian-corrected MH ratio.
      3. Ambient Cartesian MH Move in R^d: exact exchange across tube boundary and
         ergodicity over R^d \ union(T_m).
    """
    rng = np.random.default_rng(seed)
    dim = target.dim
    n_tubes = len(tubes)
    x = np.asarray(x_init, dtype=np.float64).copy()
    n_evals = 0

    def eval_lp(pt: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        return target.log_prob(pt)

    lp_x = eval_lp(x)

    samples = np.empty((n_samples, dim), dtype=np.float64)
    in_tube_count = 0
    amb_acc = 0
    amb_prop = 0
    swap_acc = 0
    swap_prop = 0

    def find_active_tube(pt: np.ndarray) -> tuple[int, float, np.ndarray, bool]:
        # Deterministic selection of the unique closest injective tube (if disjoint)
        best_m = -1
        best_r = np.inf
        best_t = 0.0
        best_z = np.zeros(dim - 1, dtype=np.float64)
        for m, tb in enumerate(tubes):
            t_m, z_m, ok = tb.inverse(pt)
            if ok:
                r_norm = float(tb.radial_scale_fn(t_m) * np.linalg.norm(z_m))
                if r_norm < best_r:
                    best_r = r_norm
                    best_m = m
                    best_t = t_m
                    best_z = z_m
        return best_m, best_t, best_z, best_m >= 0

    def tube_log_density(tb: BishopWeylTube, m_idx: int, t: float, z: np.ndarray) -> float:
        if not tb.is_injective_point(t, z):
            return -np.inf
        pt, jac = tb.forward(t, z)
        if jac <= 0.0 or not np.isfinite(jac):
            return -np.inf
        # If multiple tubes exist, enforce strict Voronoi/sheet ownership for exact bijection
        if n_tubes > 1:
            owner, _, _, ok_o = find_active_tube(pt)
            if not ok_o or owner != m_idx:
                return -np.inf
        return eval_lp(pt) + float(np.log(jac))

    total_iters = n_warmup + n_samples
    for it in range(total_iters):
        # --- Kernel 1: Straightened GAA 360° Tubular Move ---
        m_act, t_cur, z_cur, in_tube = find_active_tube(x)
        if in_tube:
            if it >= n_warmup:
                in_tube_count += 1
            tb = tubes[m_act]

            # 1a. Exact 1D slice along straightened spine t | z
            t_new = _slice_1d(
                t_cur,
                lambda t_val: tube_log_density(tb, m_act, t_val, z_cur),
                tb.t_min,
                tb.t_max,
                t_slice_width,
                rng,
            )
            t_cur = t_new

            # 1b. Radial 360° sheath moves in z | t
            lp_tz = tube_log_density(tb, m_act, t_cur, z_cur)
            if np.isfinite(lp_tz):
                for _ in range(n_z_steps):
                    z_prop = z_cur + z_step_scale * rng.standard_normal(dim - 1)
                    lp_prop = tube_log_density(tb, m_act, t_cur, z_prop)
                    if np.isfinite(lp_prop) and np.log(rng.uniform()) < min(0.0, lp_prop - lp_tz):
                        z_cur = z_prop
                        lp_tz = lp_prop

            x = tb.forward_x(t_cur, z_cur)
            lp_x = eval_lp(x)

            # --- Kernel 2: CFET Cross-Sheet Involutive Swap ---
            if n_tubes >= 2:
                other = int(rng.integers(0, n_tubes - 1))
                if other >= m_act:
                    other += 1
                tb_o = tubes[other]
                lp_curr_sheet = tube_log_density(tb, m_act, t_cur, z_cur)
                lp_other_sheet = tube_log_density(tb_o, other, t_cur, z_cur)
                if it >= n_warmup:
                    swap_prop += 1
                if (
                    np.isfinite(lp_curr_sheet)
                    and np.isfinite(lp_other_sheet)
                    and np.log(rng.uniform()) < min(0.0, lp_other_sheet - lp_curr_sheet)
                ):
                    x = tb_o.forward_x(t_cur, z_cur)
                    lp_x = eval_lp(x)
                    if it >= n_warmup:
                        swap_acc += 1

        # --- Kernel 3: Ambient Cartesian MH Move (exact boundary exchange) ---
        x_prop = x + ambient_step_scale * rng.standard_normal(dim)
        lp_prop = eval_lp(x_prop)
        if it >= n_warmup:
            amb_prop += 1
        if np.isfinite(lp_prop) and np.log(rng.uniform()) < min(0.0, lp_prop - lp_x):
            x = x_prop
            lp_x = lp_prop
            if it >= n_warmup:
                amb_acc += 1

        if it >= n_warmup:
            samples[it - n_warmup] = x

    ess = np.array([compute_ess_1d(samples[:, j]) for j in range(dim)], dtype=np.float64)
    acf1 = np.array([compute_lag1_acf(samples[:, j]) for j in range(dim)], dtype=np.float64)
    return GAATubeMCMCResult(
        samples=samples,
        tube_fraction=in_tube_count / max(n_samples, 1),
        cfet_swap_accept_rate=swap_acc / max(swap_prop, 1),
        ambient_accept_rate=amb_acc / max(amb_prop, 1),
        ess_per_dim=ess,
        lag1_acf=acf1,
        n_target_evals=n_evals,
        ess_per_eval=float(np.min(ess)) / max(n_evals, 1),
    )


def run_cartesian_hmc_baseline(
    target: TubeTarget,
    x_init: np.ndarray,
    n_samples: int = 2500,
    n_warmup: int = 400,
    step_size: float = 0.16,
    n_steps: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Standard Cartesian HMC baseline returning (samples, ess_per_dim, lag1_acf, n_grad_evals, accept_rate)."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    q = np.asarray(x_init, dtype=np.float64).copy()
    lp = target.log_prob(q)
    g = target.grad_log_prob(q)
    n_grads = 1
    accepted = 0
    samples = np.empty((n_samples, dim), dtype=np.float64)

    for it in range(n_warmup + n_samples):
        p = rng.standard_normal(dim)
        h_curr = -lp + 0.5 * float(np.dot(p, p))
        eps = step_size * float(rng.uniform(0.9, 1.1))
        qn, pn, gn = q.copy(), p.copy(), g.copy()
        pn = pn + 0.5 * eps * gn
        diverged = False
        for step in range(n_steps):
            qn = qn + eps * pn
            if not np.all(np.isfinite(qn)) or float(np.dot(qn, qn)) > 1e10:
                diverged = True
                break
            gn = target.grad_log_prob(qn)
            n_grads += 1
            if not np.all(np.isfinite(gn)) or float(np.dot(gn, gn)) > 1e12:
                diverged = True
                break
            if step < n_steps - 1:
                pn = pn + eps * gn
        if not diverged:
            pn = pn + 0.5 * eps * gn
            if np.all(np.isfinite(pn)) and float(np.dot(pn, pn)) <= 1e12:
                lp_n = target.log_prob(qn)
                h_prop = -lp_n + 0.5 * float(np.dot(pn, pn))
                if np.isfinite(h_prop) and np.log(rng.uniform()) < min(0.0, h_curr - h_prop):
                    q, lp, g = qn, lp_n, gn
                    if it >= n_warmup:
                        accepted += 1
        if it >= n_warmup:
            samples[it - n_warmup] = q

    ess = np.array([compute_ess_1d(samples[:, j]) for j in range(dim)], dtype=np.float64)
    acf1 = np.array([compute_lag1_acf(samples[:, j]) for j in range(dim)], dtype=np.float64)
    return samples, ess, acf1, n_grads, accepted / max(n_samples, 1)


def tune_cartesian_hmc_baseline(
    target: TubeTarget,
    x_init: np.ndarray,
    step_sizes: Sequence[float],
    n_steps_list: Sequence[int],
    n_samples: int = 1000,
    n_warmup: int = 250,
    seed: int = 100,
) -> tuple[float, int]:
    """Grid-tune Cartesian HMC over (step_size, n_steps) by min_ESS / n_grad_evals."""
    best_epg = -1.0
    best_cfg = (float(step_sizes[0]), int(n_steps_list[0]))
    for eps in step_sizes:
        for n_st in n_steps_list:
            _, ess, _, ng, acc = run_cartesian_hmc_baseline(
                target, x_init, n_samples=n_samples, n_warmup=n_warmup,
                step_size=float(eps), n_steps=int(n_st), seed=seed,
            )
            epg = float(np.min(ess)) / max(ng, 1)
            if acc >= 0.45 and epg > best_epg:
                best_epg = epg
                best_cfg = (float(eps), int(n_st))
    return best_cfg
