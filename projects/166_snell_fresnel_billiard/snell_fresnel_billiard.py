"""Snell-Fresnel Optical-Lens Symplectic Billiard (Wild DNA #166, T2 MH-exact).

Constructs a piecewise-constant Voronoi optical potential surrogate U_hat(q) = U_hat_k
for q in V_k. Inside each convex Voronoi cell, grad U_hat = 0, so Hamiltonian rays
travel in exact straight lines. At cell facets (bisecting hyperplanes with unit normal
nu pointing from cell k to neighbor j), rays obey exact optical Snell refraction or
Total Internal Reflection (TIR):

    p_perp = p . nu,   p_par = p - p_perp * nu,   dU = U_hat_j - U_hat_k
    if 0.5 * p_perp^2 > dU:
        p_perp' = sgn(p_perp) * sqrt(p_perp^2 - 2 * dU)   # Snell refraction into cell j
        p' = p_par + p_perp' * nu
    else:
        p' = p - 2 * p_perp * nu                          # Total Internal Reflection in cell k

For any fixed integration time T > 0, the resulting ray-tracing map Psi_T(q, p):
  1. Preserves the surrogate Hamiltonian H_hat(q, p) = U_hat(q) + 0.5 * ||p||^2 exactly.
  2. Has exact unit Jacobian |det D Psi_T| = 1 (normal position stretch p_perp'/p_perp
     cancels normal momentum compression p_perp/p_perp').
  3. Is exactly time-reversible under momentum flip R(q, p) = (q, -p).

Therefore a single endpoint Metropolis-Hastings check requiring only ONE exact target
evaluation U(q_T) per multi-bounce ray:

    alpha = min(1, exp(-[U(q_T) - U_hat(q_T)] + [U(q_0) - U_hat(q_0)]))

preserves the exact target distribution pi(q) proportional to exp(-U(q)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class RayStats:
    """Diagnostics from a single Snell-Fresnel billiard trajectory."""

    n_refractions: int
    n_reflections: int
    hit_max_bounces: bool
    surrogate_dh: float
    waypoints: np.ndarray | None = None


@dataclass
class VoronoiOpticalField:
    """Piecewise-constant Voronoi potential surrogate U_hat(q) = values[argmin_k ||q - sites[k]||]."""

    sites: np.ndarray  # (K, d)
    values: np.ndarray  # (K,)

    def __post_init__(self) -> None:
        self.sites = np.asarray(self.sites, dtype=np.float64)
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.sites.ndim != 2:
            raise ValueError(f"sites must be 2D (K, d), got shape {self.sites.shape}")
        if self.values.shape != (self.sites.shape[0],):
            raise ValueError(f"values shape {self.values.shape} != ({self.sites.shape[0]},)")
        if not (np.all(np.isfinite(self.sites)) and np.all(np.isfinite(self.values))):
            raise ValueError("sites and values must be finite")
        # Reject exact zero-distance duplicate sites (which have undefined facet normals)
        n = self.sites.shape[0]
        if n > 1:
            diffs = self.sites[:, None, :] - self.sites[None, :, :]
            sq_dists = np.einsum("ijk,ijk->ij", diffs, diffs)
            np.fill_diagonal(sq_dists, np.inf)
            if float(np.min(sq_dists)) == 0.0:
                raise ValueError("Voronoi sites must be pairwise distinct (zero-distance duplicate found)")
        self._site_sq_norms = np.sum(self.sites**2, axis=1)

    @property
    def n_sites(self) -> int:
        return int(self.sites.shape[0])

    @property
    def dim(self) -> int:
        return int(self.sites.shape[1])

    def cell_of(self, q: np.ndarray) -> int:
        """Return index of the nearest Voronoi site."""
        diff = self.sites - q[None, :]
        d2 = np.einsum("ij,ij->i", diff, diff)
        return int(np.argmin(d2))

    def potential(self, q: np.ndarray) -> float:
        return float(self.values[self.cell_of(q)])

    def next_boundary(
        self,
        q: np.ndarray,
        p: np.ndarray,
        cell_id: int,
    ) -> tuple[float, int, np.ndarray | None]:
        """Exact earliest exit time from Voronoi cell `cell_id` along ray q + t * p.

        For each site j != cell_id, the bisecting hyperplane passes through the midpoint
        m_{kj} = 0.5 * (s_j + s_k) with outward unit normal n_hat = (s_j - s_k) / ||s_j - s_k||.
        Using unit normals makes the facet-crossing check scale-invariant even for very
        closely spaced sites: the ray moves toward site j iff v_dot_n = p . n_hat > 0,
        hitting at t_j = ((m_{kj} - q) . n_hat) / v_dot_n.
        """
        s_k = self.sites[cell_id]
        d_vec = self.sites - s_k[None, :]  # (K, d)
        dists = np.linalg.norm(d_vec, axis=1)  # (K,)
        nonzero = dists > 0.0
        nonzero[cell_id] = False
        if not np.any(nonzero):
            return float("inf"), -1, None

        nz_indices = np.flatnonzero(nonzero)
        n_hat = d_vec[nz_indices] / dists[nz_indices, None]  # unit outward normals
        v_dot_n = n_hat @ p
        approaching = v_dot_n > 0.0
        if not np.any(approaching):
            return float("inf"), -1, None

        cand_indices = nz_indices[approaching]
        cand_normals = n_hat[approaching]
        cand_v = v_dot_n[approaching]
        mids = 0.5 * (self.sites[cand_indices] + s_k[None, :])
        signed_dist = np.einsum("ij,ij->i", mids - q[None, :], cand_normals)
        t_v = signed_dist / cand_v
        # Ignore tiny numerical negative values from grazing/vertex precision,
        # while rejecting facets clearly behind the current point.
        t_v = np.where(t_v >= -1e-11, np.maximum(0.0, t_v), np.inf)
        local_idx = int(np.argmin(t_v))
        t_hit = float(t_v[local_idx])
        if not np.isfinite(t_hit):
            return float("inf"), -1, None

        nbr = int(cand_indices[local_idx])
        normal = cand_normals[local_idx]
        return t_hit, nbr, normal

    def trace_ray(
        self,
        q0: np.ndarray,
        p0: np.ndarray,
        duration: float,
        max_bounces: int = 256,
        record_path: bool = False,
        initial_cell: int | None = None,
        beta: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, int, RayStats]:
        """Integrate exact Snell-Fresnel billiard flow for time `duration` on beta * U_hat."""
        q = np.array(q0, dtype=np.float64, copy=True)
        p = np.array(p0, dtype=np.float64, copy=True)
        cell = self.cell_of(q) if initial_cell is None else int(initial_cell)
        beta = float(beta)
        h0 = float(beta * self.values[cell] + 0.5 * np.dot(p, p))

        waypoints = [q.copy()] if record_path else None
        t_rem = float(duration)
        n_refra = 0
        n_refle = 0
        hit_max = False

        for _ in range(max_bounces):
            if t_rem <= 1e-15:
                break
            t_hit, nbr, nu = self.next_boundary(q, p, cell)
            if nbr < 0 or t_hit >= t_rem:
                q = q + t_rem * p
                t_rem = 0.0
                if waypoints is not None:
                    waypoints.append(q.copy())
                break

            # Advance to interface
            q = q + t_hit * p
            t_rem -= t_hit
            if waypoints is not None:
                waypoints.append(q.copy())

            assert nu is not None
            p_perp = float(np.dot(p, nu))
            p_par = p - p_perp * nu
            du = float(beta * (self.values[nbr] - self.values[cell]))
            disc = p_perp * p_perp - 2.0 * du

            if disc > 0.0:
                # Exact Snell refraction into neighbor cell
                p_perp_new = np.copysign(np.sqrt(disc), p_perp)
                p = p_par + p_perp_new * nu
                cell = nbr
                n_refra += 1
            else:
                # Exact Total Internal Reflection (stay in current cell)
                p = p_par - p_perp * nu
                n_refle += 1
        else:
            if t_rem > 1e-12:
                hit_max = True

        hT = float(beta * self.values[cell] + 0.5 * np.dot(p, p))
        stats = RayStats(
            n_refractions=n_refra,
            n_reflections=n_refle,
            hit_max_bounces=hit_max,
            surrogate_dh=hT - h0,
            waypoints=np.asarray(waypoints) if waypoints is not None else None,
        )
        return q, p, cell, stats


def _kmeans_lloyd(
    points: np.ndarray,
    k: int,
    rng: np.random.Generator,
    n_iter: int = 12,
) -> np.ndarray:
    """Fast k-means++ initialization + Lloyd iterations for Voronoi lens sites."""
    n, d = points.shape
    k = min(k, n)
    # k-means++ seeding
    centers = np.empty((k, d), dtype=np.float64)
    centers[0] = points[int(rng.integers(0, n))]
    d2 = np.sum((points - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        total = float(np.sum(d2))
        if total <= 1e-18:
            centers[i] = points[int(rng.integers(0, n))]
        else:
            probs = d2 / total
            idx = int(rng.choice(n, p=probs))
            centers[i] = points[idx]
        new_d2 = np.sum((points - centers[i]) ** 2, axis=1)
        d2 = np.minimum(d2, new_d2)

    for _ in range(n_iter):
        # Assign each point to nearest center
        dists = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                new_centers[c] = np.mean(points[mask], axis=0)
        if np.max(np.abs(new_centers - centers)) < 1e-7:
            centers = new_centers
            break
        centers = new_centers
    return centers


def build_adaptive_voronoi(
    log_prob: Callable[[np.ndarray], float],
    pilot_points: np.ndarray,
    n_sites: int = 120,
    n_guard: int | None = None,
    guard_radius_mult: float = 2.6,
    seed: int = 0,
    use_cell_median: bool = True,
) -> VoronoiOpticalField:
    """Build a frozen Voronoi optical lens surrogate from pilot points.

    Places `n_sites` interior sites via k-means++ on `pilot_points` and wraps them
    in an outer shell of `n_guard` high-potential guard sites so escaping rays undergo
    Total Internal Reflection back toward the typical set.
    """
    pts = np.asarray(pilot_points, dtype=np.float64)
    n, d = pts.shape
    rng = np.random.default_rng(seed)

    interior_sites = _kmeans_lloyd(pts, n_sites, rng=rng, n_iter=15)

    # Outer TIR guard shell surrounding the pilot cloud
    if n_guard is None:
        n_guard = max(16, 4 * d)
    mean = np.mean(pts, axis=0)
    std = np.maximum(np.std(pts, axis=0), 0.25)
    if d == 2:
        angles = np.linspace(0.0, 2.0 * np.pi, n_guard, endpoint=False)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    else:
        dirs = rng.standard_normal((n_guard, d))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    # Scale radius by max Mahalanobis-like radius of pilot points
    rel = (pts - mean[None, :]) / std[None, :]
    r_max = float(np.quantile(np.linalg.norm(rel, axis=1), 0.98))
    guard_sites = mean[None, :] + (guard_radius_mult * max(r_max, 1.5)) * dirs * std[None, :]

    sites = np.vstack([interior_sites, guard_sites])
    # Deduplicate near-identical sites so bisectors are always well-defined
    keep = [0]
    for i in range(1, len(sites)):
        dmin = float(np.min(np.linalg.norm(sites[keep] - sites[i], axis=1)))
        if dmin > 1e-6:
            keep.append(i)
    sites = sites[keep]

    # Evaluate U_hat at each site
    u_sites = np.array([-float(log_prob(s)) for s in sites], dtype=np.float64)

    if use_cell_median and n >= len(interior_sites):
        # Refine interior cell potentials using pilot samples in each cell.
        # On curved narrow ridges (e.g., Banana tips), a k-means centroid can sit off-ridge
        # with U(s_k) >> U(q), creating a sticky MH trap where U(q) - U_hat(q) << 0.
        # Using any non-empty cell's pilot median capped near its cell minimum prevents traps.
        u_pilot = np.array([-float(log_prob(x)) for x in pts], dtype=np.float64)
        dists = np.sum((pts[:, None, :] - sites[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        n_int = min(len(interior_sites), len(sites))
        for k in range(n_int):
            mask = labels == k
            if np.any(mask):
                u_med = float(np.median(u_pilot[mask]))
                u_min = float(np.min(u_pilot[mask]))
                u_sites[k] = min(u_med, u_min + 1.5)

    # Replace any non-finite guard potentials with a large finite TIR barrier
    finite_vals = u_sites[np.isfinite(u_sites)]
    u_cap = float(np.max(finite_vals) + 25.0) if len(finite_vals) else 50.0
    u_sites = np.where(np.isfinite(u_sites), u_sites, u_cap)

    return VoronoiOpticalField(sites=sites, values=u_sites)


@dataclass
class BilliardConfig:
    """Configuration for the Snell-Fresnel Optical-Lens Billiard sampler."""

    t_min: float = 0.8
    t_max: float = 2.5
    max_bounces: int = 256
    n_sites: int = 120
    n_guard: int | None = None
    pilot_steps: int = 600
    pilot_rwm_scale: float = 0.6
    # Optional optical-tunneling ray fraction using scaled refractive index beta * U_hat
    # (remains 100% T2 MH-exact since beta is chosen state-independently per step)
    tunnel_prob: float = 0.0
    tunnel_beta: float = 0.12


@dataclass
class BilliardResult:
    """Samples and diagnostics returned by `SnellFresnelBilliardSampler.sample`."""

    samples: np.ndarray
    accept_rate: float
    mean_refractions: float
    mean_reflections: float
    n_target_evals: int
    field: VoronoiOpticalField


class SnellFresnelBilliardSampler:
    """T2 MH-exact Snell-Fresnel optical-lens billiard MCMC sampler.

    Uses a frozen Voronoi piecewise-constant optical surrogate during the sampling
    phase. Every multi-bounce trajectory uses ZERO target gradients and ONLY ONE
    new exact target log-density evaluation at the endpoint q_T.
    """

    def __init__(
        self,
        log_prob: Callable[[np.ndarray], float],
        dim: int,
        field: VoronoiOpticalField | None = None,
        config: BilliardConfig | None = None,
    ) -> None:
        self.log_prob = log_prob
        self.dim = int(dim)
        self.field = field
        self.config = config or BilliardConfig()

    def _run_pilot(
        self,
        q_init: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Short adaptive RWM pilot solely to seed the frozen Voronoi lens."""
        q = np.array(q_init, dtype=np.float64, copy=True)
        lp = float(self.log_prob(q))
        scale = float(self.config.pilot_rwm_scale)
        pts = [q.copy()]
        acc_win = 0
        for t in range(1, self.config.pilot_steps + 1):
            prop = q + rng.normal(0.0, scale, size=self.dim)
            lp_prop = float(self.log_prob(prop))
            if np.isfinite(lp_prop) and np.log(rng.random()) < lp_prop - lp:
                q, lp = prop, lp_prop
                acc_win += 1
            pts.append(q.copy())
            if t % 50 == 0:
                rate = acc_win / 50.0
                if rate < 0.2:
                    scale *= 0.75
                elif rate > 0.45:
                    scale *= 1.3
                acc_win = 0
        return np.asarray(pts), q

    def step(
        self,
        q: np.ndarray,
        u_q: float,
        cell_q: int,
        rng: np.random.Generator,
        record_path: bool = False,
    ) -> tuple[np.ndarray, float, int, bool, RayStats]:
        """Single MH-exact Snell-Fresnel billiard transition (1 exact target eval)."""
        assert self.field is not None
        p0 = rng.standard_normal(self.dim)
        duration = float(rng.uniform(self.config.t_min, self.config.t_max))
        beta = (
            self.config.tunnel_beta
            if (self.config.tunnel_prob > 0.0 and rng.random() < self.config.tunnel_prob)
            else 1.0
        )
        qT, pT, cell_T, stats = self.field.trace_ray(
            q,
            p0,
            duration,
            max_bounces=self.config.max_bounces,
            record_path=record_path,
            initial_cell=cell_q,
            beta=beta,
        )
        if stats.hit_max_bounces or not np.all(np.isfinite(qT)):
            return q, u_q, cell_q, False, stats

        # Single endpoint exact target evaluation
        u_qT = -float(self.log_prob(qT))
        if not np.isfinite(u_qT):
            return q, u_q, cell_q, False, stats

        # Exact MH exponent: -[U(qT) - beta*U_hat(qT)] + [U(q0) - beta*U_hat(q0)]
        u_hat_0 = float(beta * self.field.values[cell_q])
        u_hat_T = float(beta * self.field.values[cell_T])
        log_alpha = -(u_qT - u_hat_T) + (u_q - u_hat_0)

        if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
            return qT, u_qT, cell_T, True, stats
        return q, u_q, cell_q, False, stats

    def sample(
        self,
        q_init: np.ndarray,
        n_samples: int,
        burn_in: int = 200,
        seed: int = 0,
        pilot_points: np.ndarray | None = None,
    ) -> BilliardResult:
        """Run the Snell-Fresnel optical billiard sampler."""
        rng = np.random.default_rng(seed)
        q = np.array(q_init, dtype=np.float64, copy=True)

        if self.field is None:
            if pilot_points is None:
                pilot_points, q = self._run_pilot(q, rng)
            self.field = build_adaptive_voronoi(
                self.log_prob,
                pilot_points,
                n_sites=self.config.n_sites,
                n_guard=self.config.n_guard,
                seed=seed + 101,
            )

        u_q = -float(self.log_prob(q))
        cell_q = self.field.cell_of(q)
        n_evals = 1

        total_steps = burn_in + n_samples
        samples = np.empty((n_samples, self.dim), dtype=np.float64)
        n_accept = 0
        tot_refra = 0
        tot_refle = 0

        for step_idx in range(total_steps):
            q, u_q, cell_q, accepted, stats = self.step(q, u_q, cell_q, rng)
            n_evals += 1
            if step_idx >= burn_in:
                samples[step_idx - burn_in] = q
                n_accept += int(accepted)
                tot_refra += stats.n_refractions
                tot_refle += stats.n_reflections

        return BilliardResult(
            samples=samples,
            accept_rate=n_accept / max(1, n_samples),
            mean_refractions=tot_refra / max(1, n_samples),
            mean_reflections=tot_refle / max(1, n_samples),
            n_target_evals=n_evals,
            field=self.field,
        )


# ---------------------------------------------------------------------------
# Standard Atlas 2D targets (for self-contained testing and benchmarking)
# ---------------------------------------------------------------------------


def log_prob_banana_2d(q: np.ndarray) -> float:
    x, y = float(q[0]), float(q[1])
    u = y - 0.45 * (x * x - 1.0)
    return -0.5 * (x / 1.6) ** 2 - 0.5 * (u / 0.35) ** 2


def log_prob_funnel_2d(q: np.ndarray) -> float:
    x, y = float(q[0]), float(q[1])
    sig_y = 1.35
    if y < -30.0 or y > 30.0:
        return -np.inf
    return -0.5 * (y / sig_y) ** 2 - 0.5 * y - 0.5 * x * x * np.exp(-y)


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


def log_prob_ring_2d(q: np.ndarray) -> float:
    r = float(np.hypot(q[0], q[1]))
    return -0.5 * ((r - 2.5) / 0.30) ** 2
