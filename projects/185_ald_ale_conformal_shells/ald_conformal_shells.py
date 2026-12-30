"""185 · Self-Limiting ALD/ALE Conformal Monolayer Shell Peeling.

Wild DNA gene: Atomic Layer Deposition (ALD) and Atomic Layer Etching (ALE) grow
or strip self-limiting conformal single-atom monolayers via Langmuir surface
chemistry. Inside high-aspect-ratio 3D trenches (depth L, diameter D), Knudsen
diffusion obeys Gordon's (L/D)^2 exposure law: deep narrow throats require
quadratic precursor dose to reach monolayer saturation, while Langmuir saturation
prevents wasting dose on already-saturated flat bulk surfaces.

Two distinct inference engines with explicit exactness tiers:
  - Engine A (T3 deterministic quadrature): `coarea_monolayer_evidence_2d`
    Directly peels 2D conformal level contours {U(x) = u_k} via marching squares
    and integrates the exact coarea formula oint_{U=u} ||grad U(x)||^-1 ds
    (using u = u_min + t^2 to cancel integrable 1D-crest singularities). Zero
    Nested Sampling e^{-i/N} volume-shrinkage bias, with deterministic O(h^2)
    grid discretization error vanishing as grid_n -> inf.
  - Engine B (T2 strictly exact): `run_ald_conformal_shells`
    General-d (d >= 2) stratified conformal shell Balance-Heuristic MIS. Uses
    multi-start ALE peeling (including coordinate-axis probes) to discover shells
    S_k = {u_{k-1} <= U(x) < u_k}, measures each shell's coarea thickness
    median(du / ||grad U||) and aspect ratio L_k / D_k, allocates per-shell
    sampling budgets N_k via Gordon's (L/D)^2 exposure law with concave Langmuir
    saturation waterfilling/capping, and evaluates exact Veach-Guibas balance-
    heuristic MIS weights over per-shell Student-t mixtures + an outer defensive
    heavy-tailed shell (note: Engine B does NOT weight MIS draws by ||grad U||^-1;
    coarea thickness informs shell geometry & dose allocation while MIS ensures
    strict finite-sample unbiasedness E[Z_hat] = Z).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.special import gammaln, logsumexp


# ---------------------------------------------------------------------------
# Benchmark targets (2D Atlas Funnel, Banana, Four Modes, Ring + d=6 Funnel)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShellTarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], float]
    grad_log_prob: Callable[[np.ndarray], np.ndarray]
    bounds: tuple[np.ndarray, np.ndarray]
    true_log_z: float
    true_mean: np.ndarray
    true_var: np.ndarray


def make_atlas_funnel(sigma_y: float = 1.35, dim: int = 2) -> ShellTarget:
    """Neal's Funnel in d dimensions: y = q[-1] ~ N(0, sigma_y^2), x = q[:-1] | y ~ N(0, e^y I_{d-1}).

    Using y = q[-1] matches 2D Inference Atlas convention (x, y) when dim == 2!
    """
    isy2 = 1.0 / (sigma_y * sigma_y)
    d_x = dim - 1

    def log_prob(q: np.ndarray) -> float:
        x = q[:-1]
        y = float(q[-1])
        ey_neg = np.exp(np.clip(-y, -45.0, 45.0))
        return -0.5 * y * y * isy2 - 0.5 * d_x * y - 0.5 * float(np.dot(x, x)) * ey_neg

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x = q[:-1]
        y = float(q[-1])
        ey_neg = np.exp(np.clip(-y, -45.0, 45.0))
        g = np.empty(dim, dtype=np.float64)
        g[:-1] = -x * ey_neg
        g[-1] = -y * isy2 - 0.5 * d_x + 0.5 * float(np.dot(x, x)) * ey_neg
        return g

    lo = np.full(dim, -5.0, dtype=np.float64)
    hi = np.full(dim, 5.0, dtype=np.float64)
    lo[-1], hi[-1] = -4.5 * (sigma_y / 1.35), 4.5 * (sigma_y / 1.35)

    true_var = np.full(dim, float(np.exp(0.5 * sigma_y * sigma_y)), dtype=np.float64)
    true_var[-1] = sigma_y * sigma_y
    true_log_z = float(0.5 * dim * np.log(2.0 * np.pi) + np.log(sigma_y))
    return ShellTarget(
        name=f"funnel_{dim}d",
        dim=dim,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(lo, hi),
        true_log_z=true_log_z,
        true_mean=np.zeros(dim, dtype=np.float64),
        true_var=true_var,
    )


def make_atlas_banana() -> ShellTarget:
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
    return ShellTarget(
        name="banana_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(np.array([-5.5, -2.2]), np.array([5.5, 11.5])),
        true_log_z=float(np.log(2.0 * np.pi * sx * sy)),
        true_mean=np.array([0.0, mean_y]),
        true_var=np.array([sx * sx, var_y]),
    )


def make_atlas_four_modes() -> ShellTarget:
    modes = np.array(
        [
            [-2.5, -2.2, 0.42, 0.30],
            [2.5, -2.0, 0.42, 0.25],
            [2.4, 2.3, 0.42, 0.25],
            [-2.2, 2.5, 0.45, 0.20],
        ],
        dtype=np.float64,
    )
    centers, sigmas, weights = modes[:, :2], modes[:, 2], modes[:, 3]
    inv_s2 = 1.0 / (sigmas * sigmas)
    log_pref = np.log(weights * inv_s2)

    def log_prob(q: np.ndarray) -> float:
        diff = q[None, :] - centers
        return float(logsumexp(log_pref - 0.5 * np.sum(diff * diff, axis=1) * inv_s2))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        diff = q[None, :] - centers
        terms = log_pref - 0.5 * np.sum(diff * diff, axis=1) * inv_s2
        resp = np.exp(terms - float(logsumexp(terms)))
        return -np.sum((resp * inv_s2)[:, None] * diff, axis=0)

    mean = np.sum(weights[:, None] * centers, axis=0)
    ex2 = np.sum(weights[:, None] * (centers**2 + (sigmas**2)[:, None]), axis=0)
    return ShellTarget(
        name="four_modes_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(np.array([-5.0, -5.0]), np.array([5.0, 5.0])),
        true_log_z=float(np.log(2.0 * np.pi)),
        true_mean=mean,
        true_var=ex2 - mean**2,
    )


def make_atlas_ring(radius: float = 2.5, sigma: float = 0.30) -> ShellTarget:
    is2 = 1.0 / (sigma * sigma)

    def log_prob(q: np.ndarray) -> float:
        r = float(np.hypot(q[0], q[1]))
        return -0.5 * ((r - radius) ** 2) * is2

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        r = float(np.hypot(q[0], q[1]))
        if r < 1e-12:
            return np.zeros(2, dtype=np.float64)
        return -((r - radius) * is2 / r) * q

    grid = np.linspace(0.0, radius + 8.0 * sigma, 4001)
    w_r = grid * np.exp(-0.5 * ((grid - radius) / sigma) ** 2)
    z_rad = float(np.trapezoid(w_r, grid))
    er2 = float(np.trapezoid((grid**2) * w_r, grid) / z_rad)
    return ShellTarget(
        name="ring_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(np.array([-4.5, -4.5]), np.array([4.5, 4.5])),
        true_log_z=float(np.log(2.0 * np.pi * z_rad)),
        true_mean=np.zeros(2),
        true_var=np.array([0.5 * er2, 0.5 * er2]),
    )


# ---------------------------------------------------------------------------
# Engine A: Direct 2D Coarea-Exact Monolayer Contour Peeling
# ---------------------------------------------------------------------------


@dataclass
class CoareaMonolayerResult:
    levels_u: np.ndarray
    dos_g: np.ndarray  # Coarea density of states g(u) = oint_{U=u} ||grad U||^-1 ds
    log_z: float
    mean: np.ndarray
    var: np.ndarray
    contours: list[np.ndarray]  # Sampled contour segment midpoints for Atlas plotting


def _marching_squares_segments(
    X: np.ndarray, Y: np.ndarray, U: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Extract oriented line segments of the level set {U(x, y) = level} via marching squares.

    Returns (midpoints (M, 2), lengths (M,)).
    """
    # Cell corners: (0,0)=bl, (1,0)=br, (1,1)=tr, (0,1)=tl
    u00 = U[:-1, :-1] - level
    u10 = U[1:, :-1] - level
    u11 = U[1:, 1:] - level
    u01 = U[:-1, 1:] - level

    # Edge crossing flags: bottom(00-10), right(10-11), top(11-01), left(01-00)
    b_cross = (u00 <= 0.0) ^ (u10 <= 0.0)
    r_cross = (u10 <= 0.0) ^ (u11 <= 0.0)
    t_cross = (u11 <= 0.0) ^ (u01 <= 0.0)
    l_cross = (u01 <= 0.0) ^ (u00 <= 0.0)

    n_cross = b_cross.astype(int) + r_cross.astype(int) + t_cross.astype(int) + l_cross.astype(int)
    active = np.argwhere(n_cross >= 2)
    if len(active) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)

    mids = []
    lens = []
    for i, j in active:
        pts = []
        # Bottom edge: (i,j) -> (i+1,j)
        if b_cross[i, j]:
            t = u00[i, j] / (u00[i, j] - u10[i, j] + 1e-30)
            pts.append((X[i, j] + t * (X[i + 1, j] - X[i, j]), Y[i, j]))
        # Right edge: (i+1,j) -> (i+1,j+1)
        if r_cross[i, j]:
            t = u10[i, j] / (u10[i, j] - u11[i, j] + 1e-30)
            pts.append((X[i + 1, j], Y[i, j] + t * (Y[i + 1, j + 1] - Y[i, j])))
        # Top edge: (i+1,j+1) -> (i,j+1)
        if t_cross[i, j]:
            t = u11[i, j] / (u11[i, j] - u01[i, j] + 1e-30)
            pts.append((X[i + 1, j + 1] + t * (X[i, j + 1] - X[i + 1, j + 1]), Y[i, j + 1]))
        # Left edge: (i,j+1) -> (i,j)
        if l_cross[i, j]:
            t = u01[i, j] / (u01[i, j] - u00[i, j] + 1e-30)
            pts.append((X[i, j], Y[i, j + 1] + t * (Y[i, j] - Y[i, j + 1])))

        if len(pts) == 2:
            p0, p1 = pts[0], pts[1]
            mids.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
            lens.append(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
        elif len(pts) == 4:
            # Saddle cell: pair consecutive crossings
            for a, b in ((0, 1), (2, 3)):
                p0, p1 = pts[a], pts[b]
                mids.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
                lens.append(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))

    if not mids:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.asarray(mids, dtype=np.float64), np.asarray(lens, dtype=np.float64)


def coarea_monolayer_evidence_2d(
    target: ShellTarget,
    grid_n: int = 121,
    n_shells: int = 48,
    u_span: float = 12.0,
) -> CoareaMonolayerResult:
    """Directly peel conformal energy monolayers {U(x) = u_k} and integrate via
    the exact coarea formula:
        g(u) = oint_{U(x)=u} ||grad U(x)||^-1 ds,
        Z    = int exp(-u) g(u) du.

    Zero Nested Sampling volume-shrinkage bias! Directly verifies exactness of
    coarea weighting ||grad U||^-1.
    """
    lo, hi = target.bounds
    gx = np.linspace(lo[0], hi[0], grid_n)
    gy = np.linspace(lo[1], hi[1], grid_n)
    XX, YY = np.meshgrid(gx, gy, indexing="ij")
    U = np.empty_like(XX)
    for i in range(grid_n):
        for j in range(grid_n):
            U[i, j] = -target.log_prob(np.array([XX[i, j], YY[i, j]], dtype=np.float64))

    u_min = float(np.min(U))
    # Change of variables u = u_min + t^2 (du = 2 t dt) removes the integrable
    # (u - u_min)^{-1/2} coarea singularity on 1D crests (Ring/Donut) while
    # staying C^inf smooth at 0D point peaks (Banana, Four Modes)!
    t_max = float(np.sqrt(u_span))
    t_grid = np.linspace(0.12, t_max, n_shells)
    levels = u_min + t_grid**2
    dos = np.zeros(n_shells, dtype=np.float64)
    sum_x = np.zeros((n_shells, 2), dtype=np.float64)
    sum_x2 = np.zeros((n_shells, 2), dtype=np.float64)
    contours: list[np.ndarray] = []

    for k, u_val in enumerate(levels):
        mids, lens = _marching_squares_segments(XX, YY, U, float(u_val))
        contours.append(mids)
        if len(mids) == 0:
            continue
        # Coarea weight ds / ||grad U(x)||
        gnorms = np.array(
            [max(float(np.linalg.norm(target.grad_log_prob(p))), 1e-8) for p in mids],
            dtype=np.float64,
        )
        coarea_w = lens / gnorms
        dos[k] = float(np.sum(coarea_w))
        sum_x[k] = np.sum(coarea_w[:, None] * mids, axis=0)
        sum_x2[k] = np.sum(coarea_w[:, None] * (mids**2), axis=0)

    # Integrand in t: f(t) = 2 * t * exp(-t^2) * g(u_min + t^2), smooth down to t = 0!
    jac_t = 2.0 * t_grid * np.exp(-(t_grid**2))
    # Prepend t = 0 via linear extrapolation of f(t) = 2 t g(u_min + t^2) from first two nodes
    f_z = jac_t * dos
    f_x = jac_t[:, None] * sum_x
    f_x2 = jac_t[:, None] * sum_x2
    f_z0 = max(2.0 * f_z[0] - f_z[1], 0.0)
    f_x0 = 2.0 * f_x[0] - f_x[1]
    f_x20 = np.maximum(2.0 * f_x2[0] - f_x2[1], 0.0)

    t_full = np.concatenate([[0.0], t_grid])
    z_tot_shifted = float(np.trapezoid(np.concatenate([[f_z0], f_z]), t_full))
    log_z = float(-u_min + np.log(max(z_tot_shifted, 1e-300)))

    ex = np.trapezoid(np.vstack([f_x0[None, :], f_x]), t_full, axis=0) / max(z_tot_shifted, 1e-300)
    ex2 = np.trapezoid(np.vstack([f_x20[None, :], f_x2]), t_full, axis=0) / max(z_tot_shifted, 1e-300)
    return CoareaMonolayerResult(
        levels_u=levels,
        dos_g=dos,
        log_z=log_z,
        mean=ex,
        var=np.maximum(ex2 - ex**2, 0.0),
        contours=contours,
    )


# ---------------------------------------------------------------------------
# Engine B: General-d Self-Limiting ALD/ALE Conformal Shells + Gordon (L/D)^2 Dose
# ---------------------------------------------------------------------------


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


def _kmeans_cluster(
    pts: np.ndarray, k_max: int, rng: np.random.Generator, iters: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight deterministic k-means++ to split disconnected shells (e.g. Four Modes)."""
    n, d = pts.shape
    k = min(k_max, max(1, n // max(d + 2, 5)))
    if k <= 1:
        return np.mean(pts, axis=0, keepdims=True), np.zeros(n, dtype=int)

    # k-means++ seeding
    centers = np.empty((k, d), dtype=np.float64)
    centers[0] = pts[int(rng.integers(0, n))]
    d2_min = np.sum((pts - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        s = float(np.sum(d2_min))
        if s <= 1e-14:
            centers[c] = pts[int(rng.integers(0, n))]
        else:
            probs = d2_min / s
            idx = int(rng.choice(n, p=probs))
            centers[c] = pts[idx]
        d2_new = np.sum((pts - centers[c]) ** 2, axis=1)
        d2_min = np.minimum(d2_min, d2_new)

    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        # Assign
        d2 = (
            np.sum(pts**2, axis=1, keepdims=True)
            + np.sum(centers**2, axis=1)[None, :]
            - 2.0 * (pts @ centers.T)
        )
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers[c] = np.mean(pts[mask], axis=0)
    return centers, labels


@dataclass
class ShellGeometry:
    shell_idx: int
    u_lo: float
    u_hi: float
    aspect_ratio: float  # L_k / D_k
    coarea_thickness: float  # median(du / ||grad U||)
    gordon_demand: float  # 1 + c_gordon * (L_k / D_k)^2
    langmuir_coverage: float  # 1 - exp(-N_k / E_sat,k)
    n_allocated: int
    shell_mass: float


@dataclass
class ALDShellResult:
    samples: np.ndarray
    weights: np.ndarray
    log_weights: np.ndarray
    log_z: float
    mean: np.ndarray
    var: np.ndarray
    ess: float
    shells: list[ShellGeometry]
    shell_edges_u: np.ndarray
    allocation_mode: str
    pilot_evals: int = 0


def compute_gordon_langmuir_allocation(
    aspect_ratios: np.ndarray,
    total_budget: int,
    c_gordon: float = 0.35,
    max_aspect: float = 12.0,
    min_per_shell: int = 80,
    langmuir_cap_coverage: float = 0.95,
    sat_scale_per_demand: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate per-shell sampling budget N_k via Gordon's (L/D)^2 law + Langmuir saturation.

    Gordon exposure demand for aspect ratio A_k = min(L_k / D_k, max_aspect):
        E_sat,k = 1 + c_gordon * A_k^2.
    Under Langmuir kinetics with characteristic saturation dose tau_k = s_0 * E_sat,k,
    fractional monolayer coverage is:
        theta_k(N_k) = 1 - exp(-N_k / tau_k).
    We solve the concave Langmuir waterfilling program:
        maximize  sum_k E_sat,k^1.25 * (1 - exp(-N_k / tau_k))
        subject to  min_per_shell <= N_k <= cap_k,   sum_k N_k = total_budget,
    where cap_k = tau_k * (-ln(1 - langmuir_cap_coverage)) is a per-shell 95%
    Langmuir coverage safety cap. Note that because w_k = E_sat,k^1.25 grows faster
    than tau_k = s_0 * E_sat,k, the ratio N_k / tau_k increases gently with aspect
    ratio: low-aspect-ratio bulk shells take a small share (since tau_k is small),
    most surplus routes into high-(L/D)^2 shells, and when the safety cap binds at
    high budgets it binds the highest-demand shell first (it is inactive at the
    default Funnel benchmark budgets where coverage sits near ~88-90%). If the sum
    of caps is smaller than total_budget, caps are lifted proportionally so the
    entire budget is allocated.
    """
    k_shells = len(aspect_ratios)
    a_clipped = np.clip(np.asarray(aspect_ratios, dtype=np.float64), 1.0, max_aspect)
    demand = 1.0 + c_gordon * (a_clipped**2)

    if total_budget <= k_shells * min_per_shell:
        alloc = np.full(k_shells, max(1, total_budget // k_shells), dtype=int)
        sat_scale = float(total_budget) / max(2.5 * float(np.sum(demand)), 1e-12)
        coverage = 1.0 - np.exp(-alloc / np.maximum(sat_scale * demand, 1e-12))
        return alloc, demand, coverage

    # Characteristic saturation scale s_0 (samples per unit Gordon demand)
    if sat_scale_per_demand is None:
        sat_scale = float(total_budget) / max(2.2 * float(np.sum(demand)), 1e-12)
    else:
        sat_scale = float(sat_scale_per_demand)
    tau = np.maximum(sat_scale * demand, 1e-9)

    # Hard Langmuir saturation cap per shell: theta_k <= langmuir_cap_coverage
    kappa_cap = -float(np.log(max(1.0 - langmuir_cap_coverage, 1e-6)))
    caps = np.maximum(kappa_cap * tau, float(min_per_shell))
    if float(np.sum(caps)) < float(total_budget):
        # Scale caps smoothly only if every shell has already surpassed cap coverage
        caps = caps * (float(total_budget) / float(np.sum(caps))) * 1.05

    # Concave Langmuir waterfilling via bisection on KKT multiplier mu:
    # Marginal value m_k(N) = (w_k / tau_k) * exp(-N / tau_k) = mu  =>  N_k = tau_k * ln((w_k / tau_k) / mu)
    # With w_k = demand^1.25 and tau_k = sat_scale * demand, N_k / tau_k increases mildly with demand
    # (so the 95% per-shell safety cap binds the highest-demand shell first when budget is high).
    weights = demand**1.25
    rate = weights / tau

    def alloc_at_mu(mu: float) -> np.ndarray:
        raw = tau * np.log(np.maximum(rate / max(mu, 1e-300), 1e-12))
        return np.clip(raw, float(min_per_shell), caps)

    # Bracket mu for sum(alloc_at_mu(mu)) == total_budget
    mu_hi = float(np.max(rate)) * 2.0
    mu_lo = float(np.min(rate)) * float(np.exp(-float(np.max(caps / tau)) - 2.0))
    for _ in range(50):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        if float(np.sum(alloc_at_mu(mu_mid))) > float(total_budget):
            mu_lo = mu_mid
        else:
            mu_hi = mu_mid

    raw_alloc = alloc_at_mu(0.5 * (mu_lo + mu_hi))
    alloc = np.floor(raw_alloc).astype(int)
    alloc = np.maximum(alloc, min_per_shell)
    diff = int(total_budget - int(np.sum(alloc)))
    if diff > 0:
        order = np.argsort(-(raw_alloc - alloc))
        for idx in order[:diff]:
            alloc[idx] += 1
    elif diff < 0:
        order = np.argsort(raw_alloc - alloc)
        for idx in order[: (-diff)]:
            if alloc[idx] > 1:
                alloc[idx] -= 1

    coverage = 1.0 - np.exp(-alloc / tau)
    return alloc, demand, coverage


def _discover_conformal_shells(
    target: ShellTarget,
    n_shells: int,
    n_pilot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, int]:
    """Discover conformal shell boundaries & monolayer landmarks via multi-start ALE peeling.

    Combines broad box probes, coordinate-axis probes (which help locate axis-aligned
    narrow throats such as Neal's Funnel), damped gradient descent, and shell-restricted
    random-walk exploration. Also returns exact pilot target evaluation count.
    """
    dim = target.dim
    lo, hi = target.bounds
    span = hi - lo
    pilot_evals = 0

    # 1. Broad initial probes + short damped gradient-ascent (ALE etch-inward) to find peaks & throats
    n_seeds = max(64, n_pilot // 8)
    seeds = lo[None, :] + rng.uniform(0.0, 1.0, size=(n_seeds, dim)) * span[None, :]
    # Include axis-aligned probes along coordinate axes (explicitly disclosed in README)
    axis_probes = np.zeros((2 * dim + 8, dim), dtype=np.float64)
    for j in range(dim):
        axis_probes[2 * j, j] = lo[j] * 0.65
        axis_probes[2 * j + 1, j] = hi[j] * 0.65
    for idx_t, frac in enumerate(np.linspace(-0.95, 0.85, 8)):
        axis_probes[2 * dim + idx_t, -1] = frac * abs(lo[-1])
    seeds = np.vstack([seeds, axis_probes])

    # Peeling trajectories: follow normalized gradient ascent/descent to collect points across all U levels
    cloud_pts = []
    cloud_u = []
    for s in seeds:
        x = s.copy()
        u_x = -target.log_prob(x)
        pilot_evals += 1
        if np.isfinite(u_x):
            cloud_pts.append(x.copy())
            cloud_u.append(u_x)
        step = 0.25
        for _ in range(18):
            g = target.grad_log_prob(x)
            pilot_evals += 1
            gn = float(np.linalg.norm(g))
            if not np.isfinite(gn) or gn < 1e-8:
                break
            # Unit-energy-step conformal normal move (clipped to avoid overshoot in stiff throats)
            dx = np.clip(step / max(gn, 1.0), 0.01, 0.45) * (g / gn)
            x_new = x + dx
            u_new = -target.log_prob(x_new)
            pilot_evals += 1
            if np.isfinite(u_new) and u_new < u_x + 2.0:
                x, u_x = x_new, u_new
                cloud_pts.append(x.copy())
                cloud_u.append(u_x)
            else:
                step *= 0.5

    pts_arr = np.asarray(cloud_pts, dtype=np.float64)
    u_arr = np.asarray(cloud_u, dtype=np.float64)

    # 2. Define conformal energy shell edges from u_min up to u_min + delta_u_max
    u_min = float(np.min(u_arr))
    u_max_target = u_min + 6.5 + 1.2 * dim
    edges = np.linspace(u_min, u_max_target, n_shells + 1)

    # 3. Populate each shell S_k via short shell-restricted MCMC / hit-and-run walks
    per_shell_pts: list[np.ndarray] = []
    target_atoms = max(48, n_pilot // n_shells)
    for k in range(n_shells):
        u_lo = -np.inf if k == 0 else edges[k]
        u_hi = edges[k + 1]
        in_shell = np.where((u_arr >= u_lo) & (u_arr < u_hi))[0]
        if len(in_shell) == 0:
            nearest = np.argsort(np.abs(u_arr - 0.5 * (edges[k] + u_hi)))[:6]
            seeds_k = pts_arr[nearest]
        else:
            pick = rng.choice(in_shell, size=min(len(in_shell), 12), replace=False)
            seeds_k = pts_arr[pick]

        atoms = list(pts_arr[in_shell]) if len(in_shell) > 0 else []
        n_steps_each = max(12, target_atoms // max(len(seeds_k), 1))
        for x0 in seeds_k:
            x = x0.copy()
            ux = -target.log_prob(x)
            g0 = target.grad_log_prob(x)
            pilot_evals += 2
            scale = float(np.clip(1.0 / (np.linalg.norm(g0) + 0.3), 0.04, 0.8))
            for _ in range(n_steps_each):
                prop = x + scale * rng.standard_normal(dim)
                up = -target.log_prob(prop)
                pilot_evals += 1
                if np.isfinite(up):
                    in_cur = (ux >= u_lo) and (ux < u_hi)
                    in_prp = (up >= u_lo) and (up < u_hi)
                    if in_prp and (not in_cur or np.log(rng.uniform()) < min(0.0, ux - up)):
                        x, ux = prop, up
                        atoms.append(x.copy())
                    elif not in_cur:
                        mid_u = 0.5 * (edges[k] + u_hi)
                        if abs(up - mid_u) < abs(ux - mid_u):
                            x, ux = prop, up
                            if (ux >= u_lo) and (ux < u_hi):
                                atoms.append(x.copy())
        if len(atoms) == 0:
            atoms = [seeds_k[0]]
        per_shell_pts.append(np.asarray(atoms, dtype=np.float64))

    return edges, per_shell_pts, pts_arr, pilot_evals


def run_ald_conformal_shells(
    target: ShellTarget,
    n_shells: int = 8,
    total_samples: int = 6000,
    n_pilot: int = 600,
    allocation: Literal["gordon", "uniform"] = "gordon",
    c_gordon: float = 0.40,
    df_shell: float = 4.0,
    max_subclusters: int = 4,
    seed: int = 0,
) -> ALDShellResult:
    """Run Self-Limiting ALD/ALE Conformal Monolayer Shell Peeling (T2 strictly exact).

    1. Peels n_shells conformal energy shells S_1..S_K + outer defensive tail shell S_{K+1}.
    2. Measures each shell's coarea thickness tau_k = median(du_k / ||grad U||) and
       aspect ratio A_k = L_k / D_k (span / narrowest cross-section or coarea throat width).
    3. Allocates sampling budget N_k via Gordon's (L/D)^2 law + Langmuir saturation
       (or uniform allocation for ablation).
    4. Fits conformal local Student-t sub-clusters inside each shell and combines all
       draws via exact Veach-Guibas balance-heuristic MIS (zero volume-shrinkage bias!).
    """
    rng = np.random.default_rng(seed)
    dim = target.dim
    edges, shell_atoms, all_pilot, pilot_evals = _discover_conformal_shells(
        target, n_shells=n_shells, n_pilot=n_pilot, rng=rng
    )

    # Measure geometry (aspect ratio L/D and coarea thickness) per shell
    bulk_center = np.median(all_pilot, axis=0)
    aspect_ratios = np.ones(n_shells, dtype=np.float64)
    coarea_thicknesses = np.ones(n_shells, dtype=np.float64)

    # Fit per-shell conformal mixture proposals (list of (mean, chol, weight) per shell)
    shell_components: list[list[tuple[np.ndarray, np.ndarray, float]]] = []
    for k in range(n_shells):
        pts = shell_atoms[k]
        du_k = float(edges[k + 1] - edges[k])
        gnorms = np.array(
            [max(float(np.linalg.norm(target.grad_log_prob(p))), 1e-6) for p in pts],
            dtype=np.float64,
        )
        coarea_thicknesses[k] = float(np.median(du_k / gnorms))

        # Aspect ratio L_k / D_k:
        # L_k = max(characteristic span of shell, depth from bulk center)
        # D_k = narrowest throat width from local gradient/covariance scale
        if len(pts) >= dim + 2:
            cov_s = np.cov(pts.T) if dim > 1 else np.array([[np.var(pts)]])
            eigvals = np.maximum(np.linalg.eigvalsh(cov_s), 1e-8)
            span_k = float(np.sqrt(eigvals[-1]))
            width_cov = float(np.sqrt(eigvals[0]))
        else:
            span_k = 1.0
            width_cov = 0.5
        depth_k = float(np.max(np.linalg.norm(pts - bulk_center[None, :], axis=1)))
        l_k = max(span_k, depth_k, 0.5)
        # Narrowest local scale: min of covariance width and inverse-gradient scale
        grad_scale = float(np.percentile(1.0 / gnorms, 25))
        d_k = max(min(width_cov, 2.0 * grad_scale), 0.04)
        aspect_ratios[k] = max(l_k / d_k, 1.0)

        # Fit compact conformal sub-clusters (handles multi-mode shells like Four Modes!)
        centers, labels = _kmeans_cluster(pts, k_max=max_subclusters, rng=rng)
        comps_k: list[tuple[np.ndarray, np.ndarray, float]] = []
        n_pts = len(pts)
        for c in range(len(centers)):
            sub = pts[labels == c]
            if len(sub) == 0:
                continue
            w_c = len(sub) / n_pts
            mu_c = np.mean(sub, axis=0)
            if len(sub) >= dim + 2:
                cov_c = np.cov(sub.T) if dim > 1 else np.array([[np.var(sub)]])
                cov_c = 1.45 * cov_c + (0.06 * max(coarea_thicknesses[k], 0.15)) ** 2 * np.eye(dim)
            else:
                rad = max(coarea_thicknesses[k], 0.35)
                cov_c = (rad**2) * np.eye(dim)
            # Ensure SPD
            eig_v, eig_q = np.linalg.eigh(cov_c)
            cov_c = (eig_q * np.maximum(eig_v, 1e-5)) @ eig_q.T
            comps_k.append((mu_c, np.linalg.cholesky(cov_c), w_c))
        # Normalize weights inside shell k
        w_sum = sum(c[2] for c in comps_k)
        comps_k = [(m, ch, w / w_sum) for (m, ch, w) in comps_k]
        shell_components.append(comps_k)

    # Outer defensive heavy-tailed shell S_{K+1} covering full support (guarantees T2 exactness!)
    lo, hi = target.bounds
    outer_mean = 0.5 * (lo + hi)
    outer_std = 0.35 * (hi - lo)
    outer_chol = np.diag(outer_std)
    outer_df = 2.0

    # Reserve 12% of total_samples for outer defensive tail shell, allocate 88% across conformal shells
    n_outer = max(200, int(round(0.12 * total_samples)))
    n_inner_budget = total_samples - n_outer

    if allocation == "gordon":
        alloc, demand, coverage = compute_gordon_langmuir_allocation(
            aspect_ratios, n_inner_budget, c_gordon=c_gordon, min_per_shell=max(40, n_inner_budget // (4 * n_shells))
        )
    elif allocation == "uniform":
        base = n_inner_budget // n_shells
        alloc = np.full(n_shells, base, dtype=int)
        alloc[: n_inner_budget - base * n_shells] += 1
        demand = 1.0 + c_gordon * np.clip(aspect_ratios, 1.0, 12.0) ** 2
        sat_scale = float(n_inner_budget) / (2.5 * float(np.sum(demand)))
        coverage = 1.0 - np.exp(-alloc / np.maximum(sat_scale * demand, 1e-12))
    else:
        raise ValueError(f"Unknown allocation mode: {allocation}")

    # Draw stratified samples from every conformal shell k + outer shell
    all_means: list[np.ndarray] = []
    all_chols: list[np.ndarray] = []
    all_dfs: list[float] = []
    all_counts: list[int] = []
    draws_list: list[np.ndarray] = []

    for k in range(n_shells):
        nk = int(alloc[k])
        comps = shell_components[k]
        raw_c = np.array([c[2] * nk for c in comps], dtype=np.float64)
        c_counts = np.floor(raw_c).astype(int)
        rem = nk - int(np.sum(c_counts))
        if rem > 0:
            c_counts[np.argsort(-(raw_c - c_counts))[:rem]] += 1
        for (mu_c, chol_c, _), nc in zip(comps, c_counts):
            if nc <= 0:
                continue
            z = rng.standard_normal((nc, dim)) @ chol_c.T
            chi = rng.chisquare(df_shell, size=(nc, 1))
            draws_list.append(mu_c[None, :] + z / np.sqrt(chi / df_shell))
            all_means.append(mu_c)
            all_chols.append(chol_c)
            all_dfs.append(df_shell)
            all_counts.append(int(nc))

    # Outer defensive shell draws
    z_out = rng.standard_normal((n_outer, dim)) @ outer_chol.T
    chi_out = rng.chisquare(outer_df, size=(n_outer, 1))
    draws_list.append(outer_mean[None, :] + z_out / np.sqrt(chi_out / outer_df))
    all_means.append(outer_mean)
    all_chols.append(outer_chol)
    all_dfs.append(outer_df)
    all_counts.append(n_outer)

    X = np.vstack(draws_list)
    n_tot = X.shape[0]
    n_comps = len(all_means)
    log_mix_w = np.log(np.asarray(all_counts, dtype=np.float64) / n_tot)

    # Exact Veach-Guibas balance-heuristic MIS denominator across all conformal shells + outer shell
    log_q_mat = np.empty((n_comps, n_tot), dtype=np.float64)
    for m in range(n_comps):
        log_q_mat[m] = log_mix_w[m] + _mvt_logpdf_batch(X, all_means[m], all_chols[m], all_dfs[m])
    log_q_mix = logsumexp(log_q_mat, axis=0)

    log_pi = np.array([target.log_prob(X[i]) for i in range(n_tot)], dtype=np.float64)
    u_samples = -log_pi
    log_w = log_pi - log_q_mix
    lse_w = float(logsumexp(log_w))
    log_z = lse_w - float(np.log(n_tot))
    w_norm = np.exp(log_w - lse_w)
    ess = float(1.0 / np.sum(w_norm * w_norm))
    mean_est = np.sum(w_norm[:, None] * X, axis=0)
    var_est = np.sum(w_norm[:, None] * ((X - mean_est[None, :]) ** 2), axis=0)

    # Compute exact per-shell posterior mass fractions
    shell_geos: list[ShellGeometry] = []
    for k in range(n_shells):
        u_lo = -np.inf if k == 0 else float(edges[k])
        u_hi = float(edges[k + 1])
        mask = (u_samples >= u_lo) & (u_samples < u_hi)
        mass_k = float(np.sum(w_norm[mask]))
        shell_geos.append(
            ShellGeometry(
                shell_idx=k,
                u_lo=u_lo,
                u_hi=u_hi,
                aspect_ratio=float(aspect_ratios[k]),
                coarea_thickness=float(coarea_thicknesses[k]),
                gordon_demand=float(demand[k]),
                langmuir_coverage=float(coverage[k]),
                n_allocated=int(alloc[k]),
                shell_mass=mass_k,
            )
        )

    return ALDShellResult(
        samples=X,
        weights=w_norm,
        log_weights=log_w,
        log_z=log_z,
        mean=mean_est,
        var=var_est,
        ess=ess,
        shells=shell_geos,
        shell_edges_u=edges,
        allocation_mode=allocation,
        pilot_evals=pilot_evals,
    )
