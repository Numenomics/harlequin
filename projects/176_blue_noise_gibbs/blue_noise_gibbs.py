"""176 · Blue Noise as a Lattice Gibbs Ensemble — Backward-Truncated Parallel Sampler (arXiv:2608.13446).

Exactness tier: T2 (exact lattice Gibbs conditional + consistent Horvitz-Thompson /
self-normalized importance weighting against target pi).

Core idea:
    Represent a blue-noise / hyperuniform point process as an antiferromagnetic
    (pairwise-repulsive) lattice Gibbs ensemble of binary occupancies
    eta_i in {0, 1} on a d-dimensional grid Lambda of cell centers c_i:
        P(eta) proportional to exp( sum_i h_i eta_i - 0.5 * sum_{i != j} J_{ij} eta_i eta_j ),
    with symmetric finite-range repulsion J_{ij} = J_{ji} >= 0 for ||c_i - c_j|| <= R_c.

    Single-site conditional Gibbs law:
        P(eta_i = 1 | eta_{-i}) = sigmoid(h_i - sum_{j in N(i)} J_{ij} eta_j).

    1. Density-adaptive repulsion & chemical potential:
       For a target density pi(x), we calibrate chemical potentials h_i via
       mean-field / Robbins-Monro fixed-point updates so that marginal inclusion
       probabilities p_i = P(eta_i = 1) track target density (density-adaptive
       blue noise: tight spacing in high-density basins, wide spacing in tails),
       and repulsion range/strength suppresses low-k density fluctuations
       (hyperuniform structure factor dip S(k) -> 0 as ||k|| -> 0).

    2. Causal Backward-in-Time Dependency Light-Cone Truncation (Parallel Tiles):
       Under asynchronous Glauber updates driven by a space-time field of
       random update events (t_m, site i_m, U_m ~ Unif(0, 1)):
       At update m of site i:
         - Lower unconditional threshold:  p_lo(i) = sigmoid(h_i - sum_{j in N(i)} J_{ij})
         - Upper unconditional threshold:  p_hi(i) = sigmoid(h_i)
       If U_m <= p_lo(i), then eta_i = 1 UNCONDITIONALLY (independent of neighbors!).
       If U_m >  p_hi(i), then eta_i = 0 UNCONDITIONALLY (independent of neighbors!).
       ONLY when U_m in (p_lo(i), p_hi(i)] does site i causally depend on its
       neighbors N(i) at earlier times!

       Thus a disjoint spatial tile B can be sampled independently in parallel
       by evaluating ONLY the causal backward light-cone inside a spatial collar
       B^{+W} of radius W around B. Dropping cross-collar dependencies at finite
       collar width W incurs a bounded truncation error decaying exponentially in
       W in the Dobrushin regime max_i sum_j 0.25 * J_{ij} < 1; on realizations
       where no active dependency crosses the collar boundary
       (n_boundary_truncations == 0), the tile output is bit-for-bit identical to
       a global full-lattice simulation using the same event tape.

    3. Consistent T2 Importance Weighting & Low-Variance Integration:
       Each occupied cell (eta_i = 1) emits a sub-cell jittered sample x_i.
       Exact Horvitz-Thompson unbiasedness requires the exact marginal inclusion
       probabilities p_i = P(eta_i = 1). Plugging in independently calibrated
       finite-chain Rao-Blackwellized estimates p_hat_i and self-normalizing
           w_i = pi(x_i) * cell_vol / p_hat_i
       introduces finite-sample reciprocal-estimation and ratio bias, yielding a
       consistent (asymptotically unbiased as calibration chain length grows) T2
       estimator. On smooth benchmark integrands, negative pairwise correlations
       empirically reduce variance relative to matched-N i.i.d. Bernoulli draws.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import expit, logsumexp


# ---------------------------------------------------------------------------
# Standard 2D & 6D targets
# ---------------------------------------------------------------------------


def four_modes_log_prob_batch(X: np.ndarray) -> np.ndarray:
    centers = np.array([[-2.2, -2.2], [-2.2, 2.2], [2.2, -2.2], [2.2, 2.2]])
    weights = np.array([0.2, 0.3, 0.3, 0.2])
    sigma = 0.65
    diff = X[:, None, :] - centers[None, :, :]
    log_norm = -np.log(2.0 * np.pi * sigma**2)
    comp = np.log(weights)[None, :] + log_norm - 0.5 * np.sum(diff**2, axis=2) / sigma**2
    return logsumexp(comp, axis=1)


def banana_log_prob_batch(
    X: np.ndarray, a: float = 1.0, b: float = 0.75, c: float = 0.45
) -> np.ndarray:
    x0 = X[:, 0]
    x1 = X[:, 1]
    mean1 = c * (x0 * x0 - a * a)
    return (
        -0.5 * (x0 / a) ** 2
        -0.5 * ((x1 - mean1) / b) ** 2
        - np.log(2.0 * np.pi * a * b)
    )


def ring_log_prob_batch(
    X: np.ndarray, radius: float = 2.4, width: float = 0.40
) -> np.ndarray:
    r = np.linalg.norm(X, axis=1)
    return -0.5 * ((r - radius) / width) ** 2


# ---------------------------------------------------------------------------
# Lattice Geometry & Finite-Range Repulsion Graph
# ---------------------------------------------------------------------------


@dataclass
class LatticeGibbsModel:
    """Repulsive lattice Gibbs model on an arbitrary d-dimensional Cartesian grid."""

    shape: tuple[int, ...]  # grid cells per axis, e.g. (32, 32) or (3,)*6
    lo: np.ndarray  # (d,)
    hi: np.ndarray  # (d,)
    h: np.ndarray  # (N_sites,) chemical potential per site
    nbr_idx: np.ndarray  # (N_sites, K_max) padded with -1
    nbr_J: np.ndarray  # (N_sites, K_max) nonnegative repulsion weights
    periodic: bool = False

    @property
    def dim(self) -> int:
        return len(self.shape)

    @property
    def n_sites(self) -> int:
        return int(np.prod(self.shape))

    @property
    def cell_size(self) -> np.ndarray:
        return (self.hi - self.lo) / np.asarray(self.shape, dtype=np.float64)

    @property
    def cell_vol(self) -> float:
        return float(np.prod(self.cell_size))

    def cell_centers(self) -> np.ndarray:
        """Return (N_sites, d) array of cell center coordinates."""
        axes = [
            self.lo[ax] + (np.arange(n, dtype=np.float64) + 0.5) * self.cell_size[ax]
            for ax, n in enumerate(self.shape)
        ]
        grids = np.meshgrid(*axes, indexing="ij")
        return np.stack([g.ravel() for g in grids], axis=1)

    def dobrushin_constant(self) -> float:
        """Compute Dobrushin contraction constant alpha = max_i sum_j 0.25 * J_{ij}.

        When alpha < 1, the Gibbs measure is unique and backward light-cones
        decay exponentially fast in spatial radius!
        """
        return float(np.max(0.25 * np.sum(self.nbr_J, axis=1)))

    def unconditional_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (p_lo, p_hi) unconditional Gibbs acceptance bounds per site."""
        max_repulsion = np.sum(self.nbr_J, axis=1)
        p_lo = expit(self.h - max_repulsion)
        p_hi = expit(self.h)
        return p_lo, p_hi


def build_repulsive_lattice_2d(
    nx: int,
    ny: int,
    lo: np.ndarray,
    hi: np.ndarray,
    beta: float = 2.6,
    radius_cells: float = 2.2,
    h: np.ndarray | None = None,
    periodic: bool = False,
) -> LatticeGibbsModel:
    """Build 2D lattice Gibbs model with finite-range smooth Gaussian/bump repulsion."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    r_int = int(np.floor(radius_cells))
    offsets: list[tuple[int, int, float]] = []
    for di in range(-r_int, r_int + 1):
        for dj in range(-r_int, r_int + 1):
            if di == 0 and dj == 0:
                continue
            dist = float(np.hypot(di, dj))
            if dist <= radius_cells + 1e-12:
                # Smooth compactly supported repulsive kernel (1 - (r/R)^2)^2
                u = dist / (radius_cells + 0.35)
                w = beta * ((1.0 - u * u) ** 2)
                offsets.append((di, dj, w))

    n_sites = nx * ny
    k_max = len(offsets)
    nbr_idx = np.full((n_sites, k_max), -1, dtype=np.int32)
    nbr_J = np.zeros((n_sites, k_max), dtype=np.float64)

    for i in range(nx):
        for j in range(ny):
            s = i * ny + j
            slot = 0
            for di, dj, w in offsets:
                ni, nj = i + di, j + dj
                if periodic:
                    ni %= nx
                    nj %= ny
                elif not (0 <= ni < nx and 0 <= nj < ny):
                    continue
                nbr_idx[s, slot] = ni * ny + nj
                nbr_J[s, slot] = w
                slot += 1

    h_arr = np.zeros(n_sites, dtype=np.float64) if h is None else np.asarray(h, dtype=np.float64)
    return LatticeGibbsModel(
        shape=(nx, ny),
        lo=lo,
        hi=hi,
        h=h_arr,
        nbr_idx=nbr_idx,
        nbr_J=nbr_J,
        periodic=periodic,
    )


def build_density_adaptive_lattice_2d(
    log_prob_batch: Callable[[np.ndarray], np.ndarray],
    nx: int,
    ny: int,
    lo: np.ndarray,
    hi: np.ndarray,
    target_mean_occ: float = 0.22,
    beta: float = 2.4,
    radius_cells: float = 2.1,
    floor_occ: float = 0.015,
) -> LatticeGibbsModel:
    """Build density-adaptive 2D lattice Gibbs model calibrated to target pi(x).

    Uses mean-field inversion h_i = logit(p_i^*) + sum_j J_{ij} p_j^* so the
    Gibbs equilibrium occupancy tracks target density (with a safe floor so
    importance weights stay bounded in the tails!).
    """
    base = build_repulsive_lattice_2d(
        nx, ny, lo, hi, beta=beta, radius_cells=radius_cells, periodic=False
    )
    centers = base.cell_centers()
    lp = log_prob_batch(centers)
    # Normalized density per cell
    p_norm = np.exp(lp - logsumexp(lp))
    # Target desired occupancy per cell: blend target mass with small uniform floor
    # Scale so average occupancy is approx target_mean_occ and max <= 0.72
    p_raw = p_norm * (base.n_sites * target_mean_occ)
    p_des = np.clip((1.0 - floor_occ) * p_raw + floor_occ * target_mean_occ, 0.005, 0.72)

    # Mean-field chemical potential h_i = log(p_i / (1 - p_i)) + sum_j J_{ij} p_j
    nbr_p = np.where(base.nbr_idx >= 0, p_des[np.maximum(base.nbr_idx, 0)], 0.0)
    mf_field = np.sum(base.nbr_J * nbr_p, axis=1)
    h = np.log(p_des / (1.0 - p_des)) + mf_field
    base.h = h
    return base


def build_repulsive_lattice_nd(
    shape: tuple[int, ...],
    lo: np.ndarray,
    hi: np.ndarray,
    beta: float = 0.45,
    h: np.ndarray | None = None,
) -> LatticeGibbsModel:
    """Build d-dimensional (e.g. d=6) lattice Gibbs model with nearest-neighbor repulsion."""
    d = len(shape)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    n_sites = int(np.prod(shape))
    strides = np.array(
        [int(np.prod(shape[k + 1 :])) if k + 1 < d else 1 for k in range(d)],
        dtype=np.int32,
    )
    k_max = 2 * d
    nbr_idx = np.full((n_sites, k_max), -1, dtype=np.int32)
    nbr_J = np.zeros((n_sites, k_max), dtype=np.float64)

    coords = np.array(np.unravel_index(np.arange(n_sites), shape)).T  # (N, d)
    for ax in range(d):
        # +1 neighbor
        valid_p = coords[:, ax] + 1 < shape[ax]
        nbr_idx[valid_p, 2 * ax] = np.arange(n_sites)[valid_p] + strides[ax]
        nbr_J[valid_p, 2 * ax] = beta
        # -1 neighbor
        valid_m = coords[:, ax] - 1 >= 0
        nbr_idx[valid_m, 2 * ax + 1] = np.arange(n_sites)[valid_m] - strides[ax]
        nbr_J[valid_m, 2 * ax + 1] = beta

    h_arr = np.zeros(n_sites, dtype=np.float64) if h is None else np.asarray(h, dtype=np.float64)
    return LatticeGibbsModel(
        shape=shape,
        lo=lo,
        hi=hi,
        h=h_arr,
        nbr_idx=nbr_idx,
        nbr_J=nbr_J,
        periodic=False,
    )


# ---------------------------------------------------------------------------
# Global Glauber/Gibbs & Causal Backward-Truncated Parallel Tile Sampler
# ---------------------------------------------------------------------------


def gibbs_sweep_inplace(
    model: LatticeGibbsModel,
    eta: np.ndarray,
    order: np.ndarray,
    uniforms: np.ndarray,
) -> None:
    """Apply one exact single-site Glauber/Gibbs pass in order `order` using `uniforms`."""
    nbr_idx = model.nbr_idx
    nbr_J = model.nbr_J
    h = model.h
    for k in range(len(order)):
        i = int(order[k])
        nbs = nbr_idx[i]
        js = nbr_J[i]
        # Sum repulsion from occupied neighbors
        rep = 0.0
        for m in range(len(nbs)):
            nb = int(nbs[m])
            if nb < 0:
                break
            if eta[nb]:
                rep += js[m]
        p = 1.0 / (1.0 + np.exp(-(h[i] - rep)))
        eta[i] = 1 if uniforms[k] < p else 0


@dataclass
class SpaceTimeEventTape:
    """Shared deterministic space-time table of asynchronous Glauber updates.

    Allows exact side-by-side comparison of global full-lattice simulation vs.
    disjoint parallel tile backward-truncated light-cone evaluation!
    """

    sites: np.ndarray  # (E,) site index updated at event m
    uniforms: np.ndarray  # (E,) U_m ~ Unif(0, 1)


def generate_event_tape(
    n_sites: int, n_sweeps: int, rng: np.random.Generator
) -> SpaceTimeEventTape:
    n_events = n_sites * n_sweeps
    sites = rng.integers(0, n_sites, size=n_events, dtype=np.int32)
    uniforms = rng.random(n_events)
    return SpaceTimeEventTape(sites=sites, uniforms=uniforms)


def run_global_from_tape(
    model: LatticeGibbsModel,
    tape: SpaceTimeEventTape,
    eta_init: np.ndarray,
) -> np.ndarray:
    """Reference global full-lattice Gibbs run along the exact event tape."""
    eta = eta_init.astype(np.int8).copy()
    gibbs_sweep_inplace(model, eta, tape.sites, tape.uniforms)
    return eta


def backward_lightcone_tile_sample(
    model: LatticeGibbsModel,
    tape: SpaceTimeEventTape,
    tile_sites: np.ndarray,
    collar_mask: np.ndarray,
    eta_init: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """Sample `tile_sites` via causal backward-in-time dependency light-cone truncation.

    Starting at the final event time T, traces ONLY active causal dependencies
    (events where U_m lies in the undecided interval (p_lo(i), p_hi(i)]) inside
    the spatial collar `collar_mask`. Any dependency crossing outside the collar
    is truncated (falling back to `eta_init` outside the collar), introducing a
    bounded truncation error that decays exponentially in collar width W under
    Dobrushin contraction (bit-for-bit identical to the global update whenever
    `n_boundary_truncations == 0`).

    Returns:
        (tile_eta, n_lightcone_events, n_boundary_truncations)
    """
    p_lo, p_hi = model.unconditional_bounds()
    n_sites = model.n_sites
    n_events = len(tape.sites)

    # Phase 1: Backward causal pass — identify ONLY the minimal set of needed events
    needed_site = np.zeros(n_sites, dtype=bool)
    needed_site[tile_sites] = True
    active_events: list[int] = []
    n_boundary_trunc = 0

    nbr_idx = model.nbr_idx
    sites = tape.sites
    uniforms = tape.uniforms

    for m in range(n_events - 1, -1, -1):
        i = int(sites[m])
        if not needed_site[i]:
            continue
        active_events.append(m)
        # This event determines site i's state at time >= m, so earlier state of i is no longer needed
        needed_site[i] = False
        u = float(uniforms[m])
        # If u is inside the undecided interval (p_lo[i], p_hi[i]], site i depends on its neighbors!
        if p_lo[i] < u <= p_hi[i]:
            nbs = nbr_idx[i]
            for slot in range(len(nbs)):
                nb = int(nbs[slot])
                if nb < 0:
                    break
                if collar_mask[nb]:
                    needed_site[nb] = True
                else:
                    n_boundary_trunc += 1

    # Phase 2: Forward replay ONLY along the discovered causal light-cone events!
    eta = eta_init.astype(np.int8).copy()
    nbr_J = model.nbr_J
    h = model.h
    for m in reversed(active_events):
        i = int(sites[m])
        nbs = nbr_idx[i]
        js = nbr_J[i]
        rep = 0.0
        for slot in range(len(nbs)):
            nb = int(nbs[slot])
            if nb < 0:
                break
            if eta[nb]:
                rep += js[slot]
        p = 1.0 / (1.0 + np.exp(-(h[i] - rep)))
        eta[i] = 1 if uniforms[m] < p else 0

    return eta[tile_sites], len(active_events), n_boundary_trunc


def sample_gibbs_chain(
    model: LatticeGibbsModel,
    n_draws: int,
    burn_in_sweeps: int = 25,
    thin_sweeps: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `n_draws` configurations from the lattice Gibbs ensemble.

    Returns:
        configs: (n_draws, n_sites) binary int8 occupancy draws
        rb_probs: (n_sites,) Rao-Blackwellized marginal inclusion probabilities P(eta_i = 1)
    """
    rng = np.random.default_rng(seed)
    n_sites = model.n_sites
    eta = (rng.random(n_sites) < expit(model.h)).astype(np.int8)

    def do_sweep() -> None:
        order = rng.permutation(n_sites).astype(np.int32)
        u = rng.random(n_sites)
        gibbs_sweep_inplace(model, eta, order, u)

    for _ in range(burn_in_sweeps):
        do_sweep()

    configs = np.empty((n_draws, n_sites), dtype=np.int8)
    rb_accum = np.zeros(n_sites, dtype=np.float64)
    valid_nbr = model.nbr_idx >= 0
    safe_idx = np.maximum(model.nbr_idx, 0)

    for d_idx in range(n_draws):
        for _ in range(thin_sweeps):
            do_sweep()
        configs[d_idx] = eta
        # Vectorized Rao-Blackwellized conditional probability P(eta_i = 1 | eta_{-i})
        nbr_occ = np.where(valid_nbr, eta[safe_idx], 0.0)
        rep = np.sum(model.nbr_J * nbr_occ, axis=1)
        rb_accum += expit(model.h - rep)

    return configs, rb_accum / max(n_draws, 1)


# ---------------------------------------------------------------------------
# Hyperuniformity Diagnostics: Structure Factor S(k) & Pair Correlation g(r)
# ---------------------------------------------------------------------------


def structure_factor_2d(
    points: np.ndarray, box_size: float, k_max: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """Compute radially averaged structure factor S(k) = (1/N) |sum_j exp(-i k . x_j)|^2.

    For a Poisson point process, E[S(k)] = 1 for all k != 0.
    For a blue-noise / hyperuniform point process, S(k) -> 0 as ||k|| -> 0!
    """
    N = points.shape[0]
    ks_1d = np.arange(-k_max, k_max + 1)
    kx, ky = np.meshgrid(ks_1d, ks_1d, indexing="ij")
    k_int = np.column_stack([kx.ravel(), ky.ravel()])
    k_norm_int = np.linalg.norm(k_int, axis=1)
    mask = (k_norm_int > 0.0) & (k_norm_int <= k_max)
    k_int = k_int[mask]
    k_vec = (2.0 * np.pi / box_size) * k_int  # (M_k, 2)

    phases = points @ k_vec.T  # (N, M_k)
    re = np.sum(np.cos(phases), axis=0)
    im = np.sum(np.sin(phases), axis=0)
    S_all = (re * re + im * im) / max(N, 1)

    # Radial binning by integer shell
    radii = np.linalg.norm(k_vec, axis=1)
    bins = np.linspace(0.0, (2.0 * np.pi / box_size) * k_max, k_max + 1)
    k_centers, s_means = [], []
    for b in range(len(bins) - 1):
        in_bin = (radii > bins[b]) & (radii <= bins[b + 1])
        if np.any(in_bin):
            k_centers.append(float(np.mean(radii[in_bin])))
            s_means.append(float(np.mean(S_all[in_bin])))
    return np.array(k_centers), np.array(s_means)


def pair_correlation_2d(
    points: np.ndarray, box_size: float, r_max: float = 0.25, n_bins: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Compute periodic 2D pair correlation g(r) (g(r) ~ 1 for Poisson, g(r) -> 0 at small r for blue noise)."""
    N = points.shape[0]
    diff = points[:, None, :] - points[None, :, :]
    # Minimum-image periodic wrapping
    diff -= box_size * np.round(diff / box_size)
    dists = np.linalg.norm(diff, axis=2)
    iu = np.triu_indices(N, k=1)
    d_pairs = dists[iu]

    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts, _ = np.histogram(d_pairs, bins=edges)
    # Expected count in annulus pi*(r2^2 - r1^2) for N*(N-1)/2 pairs in area box_size^2
    annulus_area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    expected = (0.5 * N * (N - 1)) * (annulus_area / (box_size * box_size))
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    g_r = counts / np.maximum(expected, 1e-12)
    return r_centers, g_r


# ---------------------------------------------------------------------------
# Consistent T2 IS-Corrected Blue Noise Estimator
# ---------------------------------------------------------------------------


def jittered_is_estimate(
    model: LatticeGibbsModel,
    eta: np.ndarray,
    inclusion_probs: np.ndarray,
    log_prob_batch: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Emit sub-cell jittered points from occupied cells and compute IS weights.

    With exact marginal inclusion probabilities p_i = P(eta_i = 1), the unnormalized
    Horvitz-Thompson sum sum_i eta_i * f(x_i) * pi(x_i) * cell_vol / p_i is unbiased
    for integral f(x) pi(x) dx. Substituting finite-chain empirical estimates p_hat_i
    and self-normalizing introduces finite-sample reciprocal-estimation and ratio bias;
    consistency requires BOTH the independent calibration chain length (to remove
    inclusion-probability estimation error) AND the estimation sample size (to remove
    self-normalization ratio bias) to grow.

    Returns:
        (points (K, d), norm_weights (K,), log_z_est)
    """
    occ = np.where(eta == 1)[0]
    if len(occ) == 0:
        return np.empty((0, model.dim)), np.empty(0), -np.inf
    centers = model.cell_centers()[occ]
    jitter = (rng.random(centers.shape) - 0.5) * model.cell_size[None, :]
    pts = centers + jitter
    lp = log_prob_batch(pts)
    p_occ = np.maximum(inclusion_probs[occ], 1e-12)
    log_w = lp + np.log(model.cell_vol) - np.log(p_occ)
    log_z = float(logsumexp(log_w))
    norm_w = np.exp(log_w - log_z)
    return pts, norm_w, log_z


if __name__ == "__main__":
    # Quick structure factor demo: Blue Noise Gibbs vs Poisson on [0, 1]^2
    m = build_repulsive_lattice_2d(
        32, 32, np.zeros(2), np.ones(2), beta=3.2, radius_cells=2.2, periodic=True
    )
    m.h[:] = 1.6
    configs, probs = sample_gibbs_chain(m, n_draws=20, burn_in_sweeps=30, thin_sweeps=5, seed=0)
    rng = np.random.default_rng(1)
    s_bn_list, s_po_list = [], []
    centers = m.cell_centers()
    for cfg in configs:
        occ = np.where(cfg == 1)[0]
        pts_bn = (centers[occ] + (rng.random((len(occ), 2)) - 0.5) * m.cell_size) % 1.0
        pts_po = rng.random((len(occ), 2))
        ks, s_bn = structure_factor_2d(pts_bn, 1.0, k_max=10)
        _, s_po = structure_factor_2d(pts_po, 1.0, k_max=10)
        s_bn_list.append(s_bn)
        s_po_list.append(s_po)
    print("Low-k Structure Factor S(k):")
    print("  Blue Noise Gibbs:", np.round(np.mean(s_bn_list, axis=0)[:5], 3))
    print("  Matched Poisson: ", np.round(np.mean(s_po_list, axis=0)[:5], 3))
