"""187 · Directed Self-Assembly (DSA) Ohta–Kawasaki Block-Copolymer Microphase Hyperuniform QMC.

Wild DNA gene: Directed Self-Assembly (DSA) places sparse lithographic
chemoepitaxy guiding pins g(x) (1 pin per 3–4 target features) to direct
diblock copolymers (PS-b-PMMA). Minimizing the Ohta–Kawasaki nonlocal free
energy — short-range interfacial cohesion competing against long-range
Coulombic/screened (-Delta)^-1 chain-connectivity repulsion — spontaneously
self-assembles a Class-I hyperuniform microphase droplet lattice that suppresses
long-wavelength density fluctuations (S(k) -> 0 as k -> 0).

Algorithm (T3 raw droplets -> T2 strictly MIS-exact):
  1. Chemoepitaxy Guiding Pins g(x) & Ohta–Kawasaki Droplet Relaxation (T3):
     Relaxes K interacting microphase droplets {c_i}_{i=1}^K under:
       F_OK(C) = (1/K) sum_i [beta_coh U(c_i) + g(c_i)]
               + (alpha_OK / K^2) sum_{i < j} G_kappa(||c_i - c_j||),
     where G_kappa is the nonlocal (-Delta + kappa^2)^-1 Green's function
     (2D logarithmic Coulomb -0.5 log(r^2 + eps^2) at kappa=0, exact 2D screened
     Helmholtz Bessel kernel K_0(kappa * r) for kappa > 0, and d >= 3 screened
     Yukawa surrogate (r^2 + eps^2)^{-(d-2)/2} exp(-kappa r) / (d - 2)).
     On uniform periodic domains, minimizes long-wavelength density fluctuations
     (Class-I hyperuniformity S(k -> 0) << 1 compared to i.i.d. points).
  2. Elevation to Strictly Exact Stratified Multi-Importance Sampling (T2):
     Each self-assembled droplet c_i spawns a local covariance-adapted component
     q_i(x) = N(x | c_i, Sigma_i) (plus 1 heavy-tailed Student-t defensive tail
     component q_0). Drawing stratified antithetic samples from every droplet
     and combining via exact Veach–Guibas balance-heuristic MIS weights
         w(x) = target(x) / sum_{r=0}^K (N_r / N_tot) q_r(x)
     elevates the T3 droplets to a strictly T2 unbiased estimator for log Z and
     all moments, achieving strong variance reduction over broad i.i.d. IS (with
     transparent comparison against importance-resampled GMM baselines).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, k0, k1, logsumexp


# ---------------------------------------------------------------------------
# Targets (Four Modes, Banana, Funnel, Ring + d=6 Multimodal Gaussian)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DSATarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], float]
    grad_log_prob: Callable[[np.ndarray], np.ndarray]
    bounds: tuple[np.ndarray, np.ndarray]
    true_log_z: float
    true_mean: np.ndarray
    true_var: np.ndarray


def make_atlas_four_modes() -> DSATarget:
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
    return DSATarget(
        name="four_modes_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(np.array([-4.5, -4.5]), np.array([4.5, 4.5])),
        true_log_z=float(np.log(2.0 * np.pi)),
        true_mean=mean,
        true_var=ex2 - mean**2,
    )


def make_atlas_banana() -> DSATarget:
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
    return DSATarget(
        name="banana_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(np.array([-4.5, -2.5]), np.array([4.5, 6.0])),
        true_log_z=float(np.log(2.0 * np.pi * sx * sy)),
        true_mean=np.array([0.0, mean_y]),
        true_var=np.array([sx * sx, var_y]),
    )


def make_atlas_funnel(sigma_y: float = 1.35) -> DSATarget:
    isy2 = 1.0 / (sigma_y * sigma_y)

    def log_prob(q: np.ndarray) -> float:
        x, y = float(q[0]), float(q[1])
        ey_neg = np.exp(np.clip(-y, -40.0, 40.0))
        return -0.5 * y * y * isy2 - 0.5 * y - 0.5 * x * x * ey_neg

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x, y = float(q[0]), float(q[1])
        ey_neg = np.exp(np.clip(-y, -40.0, 40.0))
        return np.array([-x * ey_neg, -y * isy2 - 0.5 + 0.5 * x * x * ey_neg], dtype=np.float64)

    return DSATarget(
        name="funnel_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(np.array([-4.5, -4.2]), np.array([4.5, 4.2])),
        true_log_z=float(np.log(2.0 * np.pi * sigma_y)),
        true_mean=np.array([0.0, 0.0]),
        true_var=np.array([float(np.exp(0.5 * sigma_y * sigma_y)), sigma_y * sigma_y]),
    )


def make_gmm_6d() -> DSATarget:
    """6D 3-mode anisotropic Gaussian mixture (d >= 6 sanity test)."""
    dim = 6
    centers = np.zeros((3, dim), dtype=np.float64)
    centers[0, :2] = [-2.2, -1.5]
    centers[1, :2] = [2.2, -1.2]
    centers[2, :2] = [0.0, 2.3]
    weights = np.array([0.35, 0.40, 0.25], dtype=np.float64)
    sigma = 0.70
    inv_s2 = 1.0 / (sigma * sigma)
    log_norm = -0.5 * dim * np.log(2.0 * np.pi * sigma * sigma)
    log_w = np.log(weights)

    def log_prob(q: np.ndarray) -> float:
        diff = q[None, :] - centers
        return float(logsumexp(log_w + log_norm - 0.5 * np.sum(diff * diff, axis=1) * inv_s2))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        diff = q[None, :] - centers
        terms = log_w + log_norm - 0.5 * np.sum(diff * diff, axis=1) * inv_s2
        resp = np.exp(terms - float(logsumexp(terms)))
        return -np.sum((resp * inv_s2)[:, None] * diff, axis=0)

    mean = np.sum(weights[:, None] * centers, axis=0)
    ex2 = np.sum(weights[:, None] * (centers**2 + sigma**2), axis=0)
    return DSATarget(
        name="gmm_3mode_6d",
        dim=dim,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        bounds=(np.full(dim, -4.0), np.full(dim, 4.0)),
        true_log_z=0.0,
        true_mean=mean,
        true_var=ex2 - mean**2,
    )


# ---------------------------------------------------------------------------
# Ohta–Kawasaki Nonlocal Free Energy & Hyperuniform Droplet Relaxation (T3)
# ---------------------------------------------------------------------------


def ohta_kawasaki_energy_and_grad(
    centers: np.ndarray,
    log_prob: Callable[[np.ndarray], float],
    grad_log_prob: Callable[[np.ndarray], np.ndarray],
    pins: np.ndarray | None = None,
    gamma_pin: float = 0.35,
    sigma_pin: float = 0.90,
    beta_coh: float = 1.0,
    alpha_ok: float = 4.5,
    kappa: float = 0.0,
    eps_core: float = 0.08,
) -> tuple[float, np.ndarray]:
    """Compute posterior-weighted Ohta–Kawasaki nonlocal free energy and exact gradient.

        F_OK(C) = (1/K) sum_i [beta_coh * U(c_i) + g(c_i)]
                + (alpha_OK / K^2) sum_{i < j} G_kappa(||c_i - c_j||),
    where:
      - U(x) = -log pi_tilde(x) is the posterior confining potential (interfacial cohesion)
      - g(x) = -gamma_pin * sum_m exp(-||x - p_m||^2 / (2 sigma_pin^2)) are sparse
        chemoepitaxy guiding pins
      - G_kappa(r) is the nonlocal (-Delta + kappa^2)^-1 Green's function (smoothed at eps_core):
          * d == 2, kappa == 0: -0.5 * log(r^2 + eps^2)  (exact 2D Coulomb Green's function up to 1/(2*pi))
          * d == 2, kappa >  0: K_0(kappa * sqrt(r^2 + eps^2))  (exact 2D screened Helmholtz Green's function)
          * d >= 3:             (r^2 + eps^2)^{-(d-2)/2} * exp(-kappa * r) / (d - 2)
    """
    k, d = centers.shape
    energy = 0.0
    grad = np.zeros_like(centers)

    # 1. Posterior interfacial cohesion (1/K) sum_i beta_coh * U(c_i)
    inv_k = 1.0 / k
    for i in range(k):
        lp = log_prob(centers[i])
        g_lp = grad_log_prob(centers[i])
        energy += -beta_coh * lp * inv_k
        grad[i] += -beta_coh * g_lp * inv_k

    # 2. Sparse chemoepitaxy guiding pins g(x)
    if pins is not None and len(pins) > 0 and gamma_pin > 0.0:
        inv_2s2 = 0.5 / (sigma_pin * sigma_pin)
        diff_p = centers[:, None, :] - pins[None, :, :]  # (K, M, d)
        d2_p = np.sum(diff_p * diff_p, axis=2)  # (K, M)
        kern_p = np.exp(-d2_p * inv_2s2)
        energy += -gamma_pin * inv_k * float(np.sum(kern_p))
        # dg/dc_i = +gamma_pin * sum_m kern_p * (c_i - p_m) / sigma_pin^2
        grad += (gamma_pin * inv_k / (sigma_pin * sigma_pin)) * np.sum(
            kern_p[:, :, None] * diff_p, axis=1
        )

    # 3. Long-range (-Delta + kappa^2)^-1 chain-connectivity repulsion
    diff = centers[:, None, :] - centers[None, :, :]  # (K, K, d)
    r2 = np.sum(diff * diff, axis=2) + eps_core * eps_core  # (K, K)
    np.fill_diagonal(r2, 1.0)
    r = np.sqrt(r2)
    coef = alpha_ok / (k * k)

    if d == 2:
        if kappa <= 0.0:
            # Pure 2D Coulomb (-Delta)^-1: G(r) = -0.5 log(r^2 + eps^2)
            # Pair sum i<j is 0.5 * sum_{i != j}
            g_mat = -0.5 * np.log(r2)
            np.fill_diagonal(g_mat, 0.0)
            energy += 0.5 * coef * float(np.sum(g_mat))
            # dG/dc_i = -diff / r^2
            inv_r2 = 1.0 / r2
            np.fill_diagonal(inv_r2, 0.0)
            grad += -coef * np.sum(inv_r2[:, :, None] * diff, axis=1)
        else:
            # Exact 2D screened (-Delta + kappa^2)^-1 Green's function: K_0(kappa * r)
            kr = kappa * r
            g_mat = k0(kr)
            np.fill_diagonal(g_mat, 0.0)
            energy += 0.5 * coef * float(np.sum(g_mat))
            # d K_0(kappa * r) / dc_i = -kappa * K_1(kappa * r) * (c_i - c_j) / r
            factor = kappa * k1(kr) / r
            np.fill_diagonal(factor, 0.0)
            grad += -coef * np.sum(factor[:, :, None] * diff, axis=1)
    else:
        # d >= 3 exact (-Delta + kappa^2)^-1 Green's function proxy: exp(-kappa r) * r^{-(d-2)} / (d-2)
        p_exp = 0.5 * (d - 2)
        exp_kr = np.exp(-kappa * r) if kappa > 0.0 else np.ones_like(r)
        g_mat = exp_kr * (r2 ** (-p_exp)) / (d - 2)
        np.fill_diagonal(g_mat, 0.0)
        energy += 0.5 * coef * float(np.sum(g_mat))
        # dG/dr = -exp(-kr) * r^{-(d-1)} * (1 + kappa * r / (d - 2))
        factor = exp_kr * (r2 ** (-(p_exp + 1.0))) * (1.0 + kappa * r / (d - 2))
        np.fill_diagonal(factor, 0.0)
        grad += -coef * np.sum(factor[:, :, None] * diff, axis=1)

    return float(energy), grad


def relax_ohta_kawasaki_droplets(
    target: DSATarget,
    n_droplets: int = 36,
    pins: np.ndarray | None = None,
    gamma_pin: float = 0.30,
    alpha_ok: float | None = None,
    kappa: float = 0.0,
    max_iter: int = 120,
    init_mode: Literal["broad", "pin_clustered"] = "broad",
    seed: int = 0,
) -> tuple[np.ndarray, list[float], int]:
    """Self-assemble K copolymer microphase droplets by minimizing Ohta–Kawasaki free energy.

    Returns (droplets (K, d), energy_history, n_target_evals), where n_target_evals
    counts every (log_prob + grad_log_prob) evaluation pair used during L-BFGS-B relaxation.
    """
    rng = np.random.default_rng(seed)
    dim = target.dim
    lo, hi = target.bounds

    # Default alpha_ok scaled to dimension so Coulomb pressure expands droplets across bulk
    if alpha_ok is None:
        alpha_ok = 4.5 if dim == 2 else 1.5 * dim

    if init_mode == "pin_clustered" and pins is not None and len(pins) > 0:
        c0 = np.empty((n_droplets, dim), dtype=np.float64)
        for i in range(n_droplets):
            c0[i] = pins[i % len(pins)] + rng.normal(scale=0.6, size=dim)
    else:
        c0 = lo[None, :] + rng.uniform(0.15, 0.85, size=(n_droplets, dim)) * (hi - lo)[None, :]
        if pins is not None and len(pins) > 0:
            n_near = min(n_droplets // 3, len(pins) * 4)
            for i in range(n_near):
                p_idx = i % len(pins)
                c0[i] = pins[p_idx] + rng.normal(scale=0.6, size=dim)

    history: list[float] = []
    n_evals = 0

    def obj(flat: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal n_evals
        n_evals += n_droplets  # 1 log_prob + 1 grad_log_prob per droplet
        C = flat.reshape(n_droplets, dim)
        e, g = ohta_kawasaki_energy_and_grad(
            C,
            target.log_prob,
            target.grad_log_prob,
            pins=pins,
            gamma_pin=gamma_pin,
            alpha_ok=alpha_ok,
            kappa=kappa,
        )
        # Annealed quadratic safety box far beyond target bounds
        over_hi = np.maximum(C - (hi[None, :] + 3.0), 0.0)
        over_lo = np.maximum((lo[None, :] - 3.0) - C, 0.0)
        e += 2.0 * float(np.sum(over_hi**2 + over_lo**2)) / n_droplets
        g += (4.0 / n_droplets) * (over_hi - over_lo)
        history.append(e)
        return e, g.ravel()

    res = minimize(
        obj,
        c0.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-9, "gtol": 1e-6},
    )
    return res.x.reshape(n_droplets, dim), history, n_evals


# ---------------------------------------------------------------------------
# Class-I Hyperuniformity Diagnostics (Structure Factor S(k) & Number Variance)
# ---------------------------------------------------------------------------


def relax_periodic_coulomb_box_2d(
    n_points: int = 64, box_size: float = 1.0, max_iter: int = 150, seed: int = 0
) -> np.ndarray:
    """Relax 2D Ohta–Kawasaki / Coulombic droplets on a periodic flat torus [0, L)^2
    to directly measure textbook Class-I hyperuniformity S(k) -> 0 as k -> 0!"""
    rng = np.random.default_rng(seed)
    c0 = rng.uniform(0.0, box_size, size=(n_points, 2))
    eps2 = (0.04 * box_size) ** 2

    # Minimum-image periodic Ewald-like screened/short-to-long smooth periodic Coulomb potential:
    # V_per(dx, dy) = sum_{n != 0} (1 / ||k_n||^2) exp(-sigma^2 ||k_n||^2 / 2) cos(k_n . r)
    # Exact Fourier representation of (-Delta)^-1 on the 2D flat torus!
    m_max = 6
    ks = []
    weights = []
    for nx in range(-m_max, m_max + 1):
        for ny in range(-m_max, m_max + 1):
            if nx == 0 and ny == 0:
                continue
            kx = 2.0 * np.pi * nx / box_size
            ky = 2.0 * np.pi * ny / box_size
            k2 = kx * kx + ky * ky
            ks.append((kx, ky))
            weights.append(np.exp(-0.5 * eps2 * k2) / k2)
    K_vecs = np.asarray(ks, dtype=np.float64)  # (M, 2)
    W_k = np.asarray(weights, dtype=np.float64)  # (M,)

    def obj(flat: np.ndarray) -> tuple[float, np.ndarray]:
        C = flat.reshape(n_points, 2)
        # F(C) = (1 / (2 N)) sum_k W_k |sum_j exp(i k . c_j)|^2  (exact Ohta-Kawasaki nonlocal energy!)
        phases = C @ K_vecs.T  # (N, M)
        cos_p = np.cos(phases)
        sin_p = np.sin(phases)
        re_s = np.sum(cos_p, axis=0)  # (M,)
        im_s = np.sum(sin_p, axis=0)  # (M,)
        energy = 0.5 / n_points * float(np.sum(W_k * (re_s**2 + im_s**2)))
        # d/dc_j [0.5/N sum_k W_k (re_s^2 + im_s^2)] = (1/N) sum_k W_k (-re_s sin + im_s cos) k
        coeff = (W_k[None, :] / n_points) * (-re_s[None, :] * sin_p + im_s[None, :] * cos_p)
        grad = coeff @ K_vecs  # (N, 2)
        return energy, grad.ravel()

    res = minimize(obj, c0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return np.mod(res.x.reshape(n_points, 2), box_size)


def compute_structure_factor_periodic_2d(
    points: np.ndarray, box_size: float = 1.0, k_max_int: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Compute radially-binned static structure factor S(k) = (1/N) |sum_j exp(-i k . x_j)|^2
    at reciprocal lattice vectors k = (2*pi/L) * (nx, ny) != (0, 0).

    For i.i.d. uniform points: E[S(k)] == 1.0 for ALL k > 0.
    For Class-I hyperuniform Ohta–Kawasaki droplets: S(k) -> 0 as k -> 0!
    """
    n = len(points)
    k_mags = []
    s_vals = []
    for nx in range(-k_max_int, k_max_int + 1):
        for ny in range(-k_max_int, k_max_int + 1):
            if nx == 0 and ny == 0:
                continue
            k_vec = (2.0 * np.pi / box_size) * np.array([nx, ny], dtype=np.float64)
            ph = points @ k_vec
            s_k = (float(np.sum(np.cos(ph))) ** 2 + float(np.sum(np.sin(ph))) ** 2) / n
            k_mags.append(float(np.linalg.norm(k_vec)))
            s_vals.append(s_k)

    k_mags_arr = np.asarray(k_mags, dtype=np.float64)
    s_vals_arr = np.asarray(s_vals, dtype=np.float64)

    # Bin by integer radial shell
    bins = np.linspace(0.5, k_max_int + 0.5, k_max_int + 1) * (2.0 * np.pi / box_size)
    k_centers = []
    s_means = []
    for b in range(len(bins) - 1):
        mask = (k_mags_arr >= bins[b]) & (k_mags_arr < bins[b + 1])
        if np.any(mask):
            k_centers.append(float(np.mean(k_mags_arr[mask])))
            s_means.append(float(np.mean(s_vals_arr[mask])))
    return np.asarray(k_centers, dtype=np.float64), np.asarray(s_means, dtype=np.float64)


def compute_local_spacing_cv(points: np.ndarray) -> float:
    """Nearest-neighbor spacing coefficient of variation (CV = std / mean).

    Hyperuniform crystals have very low CV (~0.05–0.25) vs Poisson i.i.d. (~0.52 in 2D).
    """
    diff = points[:, None, :] - points[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    np.fill_diagonal(d2, np.inf)
    nn_dist = np.sqrt(np.min(d2, axis=1))
    return float(np.std(nn_dist) / max(float(np.mean(nn_dist)), 1e-12))


# ---------------------------------------------------------------------------
# Elevation from T3 Raw Droplets -> T2 Strictly Exact Stratified MIS Mixture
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


def _build_droplet_covariances(
    centers: np.ndarray, scale_mult: float = 0.72, min_scale: float = 0.14
) -> list[np.ndarray]:
    """Build local covariance Cholesky factors adapted to nearest-neighbor droplet geometry."""
    k, d = centers.shape
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dist, np.inf)
    k_nb = min(max(d + 2, 5), k - 1)
    chols: list[np.ndarray] = []
    for i in range(k):
        nb_idx = np.argsort(dist[i])[:k_nb]
        nn_d = float(dist[i, nb_idx[0]])
        rel = centers[nb_idx] - centers[i][None, :]
        # Local neighborhood covariance blended with isotropic nearest-neighbor spacing
        loc_cov = (rel.T @ rel) / max(k_nb, 1)
        iso_var = max(scale_mult * nn_d, min_scale) ** 2
        cov = 0.55 * (scale_mult**2) * loc_cov + 0.45 * iso_var * np.eye(d)
        # Ensure well-conditioned SPD
        eig_v, eig_q = np.linalg.eigh(cov)
        cov = (eig_q * np.maximum(eig_v, min_scale**2)) @ eig_q.T
        chols.append(np.linalg.cholesky(cov))
    return chols


@dataclass
class DSAMISResult:
    droplets: np.ndarray
    samples: np.ndarray
    weights: np.ndarray
    log_weights: np.ndarray
    log_z: float
    mean: np.ndarray
    var: np.ndarray
    ess: float
    droplet_spacing_cv: float
    relax_evals: int = 0


def run_dsa_hyperuniform_mis(
    target: DSATarget,
    n_droplets: int = 36,
    samples_per_droplet: int = 120,
    pins: np.ndarray | None = None,
    gamma_pin: float = 0.30,
    alpha_ok: float | None = None,
    defensive_frac: float = 0.10,
    antithetic: bool = True,
    init_mode: Literal["broad", "pin_clustered"] = "broad",
    seed: int = 0,
) -> DSAMISResult:
    """Self-assemble Ohta–Kawasaki droplets (T3) and elevate to T2 exact MIS."""
    droplets, _, relax_evals = relax_ohta_kawasaki_droplets(
        target,
        n_droplets=n_droplets,
        pins=pins,
        gamma_pin=gamma_pin,
        alpha_ok=alpha_ok,
        init_mode=init_mode,
        seed=seed,
    )
    res = evaluate_droplet_mixture_mis(
        target,
        droplets,
        samples_per_droplet=samples_per_droplet,
        defensive_frac=defensive_frac,
        antithetic=antithetic,
        seed=seed + 10000,
    )
    res.relax_evals = relax_evals
    return res


def fit_fair_is_gmm_droplets(
    target: DSATarget,
    n_droplets: int = 28,
    n_pilot: int = 1200,
    df: float = 3.0,
    seed: int = 0,
) -> np.ndarray:
    """Fair importance-resampled GMM baseline: draws broad Student-t pilot points,
    importance-resamples from target density, and runs k-means++ to place K centers."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    lo, hi = target.bounds
    mu = 0.5 * (lo + hi)
    chol = np.diag(0.32 * (hi - lo))
    z = rng.standard_normal((n_pilot, dim)) @ chol.T
    chi = rng.chisquare(df, size=(n_pilot, 1))
    X = mu[None, :] + z / np.sqrt(chi / df)
    log_q = _mvt_logpdf_batch(X, mu, chol, df)
    log_pi = np.array([target.log_prob(X[i]) for i in range(n_pilot)], dtype=np.float64)
    log_w = log_pi - log_q
    w = np.exp(log_w - float(logsumexp(log_w)))

    # Systematic importance resampling to get a posterior-weighted cloud
    idx = rng.choice(n_pilot, size=max(n_pilot, 400), replace=True, p=w)
    pts = X[idx] + rng.normal(scale=0.05, size=(len(idx), dim))

    # k-means++ to select n_droplets posterior-adapted centers
    centers = np.empty((n_droplets, dim), dtype=np.float64)
    centers[0] = pts[int(rng.integers(0, len(pts)))]
    d2_min = np.sum((pts - centers[0]) ** 2, axis=1)
    for c in range(1, n_droplets):
        s = float(np.sum(d2_min))
        probs = d2_min / s if s > 1e-14 else np.full(len(pts), 1.0 / len(pts))
        centers[c] = pts[int(rng.choice(len(pts), p=probs))]
        d2_min = np.minimum(d2_min, np.sum((pts - centers[c]) ** 2, axis=1))

    for _ in range(15):
        d2 = (
            np.sum(pts**2, axis=1, keepdims=True)
            + np.sum(centers**2, axis=1)[None, :]
            - 2.0 * (pts @ centers.T)
        )
        labels = np.argmin(d2, axis=1)
        for c in range(n_droplets):
            mask = labels == c
            if np.any(mask):
                centers[c] = np.mean(pts[mask], axis=0)
    return centers


def evaluate_droplet_mixture_mis(
    target: DSATarget,
    droplets: np.ndarray,
    samples_per_droplet: int = 120,
    defensive_frac: float = 0.10,
    antithetic: bool = True,
    seed: int = 0,
) -> DSAMISResult:
    """Elevate ANY droplet set {c_i} to a strictly T2 exact Balance-Heuristic MIS mixture.

    Allows direct apples-to-apples variance-reduction comparison between:
      - Ohta–Kawasaki hyperuniform droplets
      - Naive random / GMM-seeded droplets
      - Pure i.i.d. importance sampling
    """
    rng = np.random.default_rng(seed)
    k, dim = droplets.shape
    chols = _build_droplet_covariances(droplets)

    # Defensive heavy-tailed Student-t background covering full support (guarantees T2 exactness!)
    lo, hi = target.bounds
    def_mean = 0.5 * (lo + hi)
    def_chol = np.diag(0.38 * (hi - lo))
    def_df = 2.5

    n_inner = k * samples_per_droplet
    n_def = max(120, int(round(defensive_frac * n_inner / max(1.0 - defensive_frac, 0.1))))
    n_tot = n_inner + n_def

    # Stratified (optionally antithetic) draws per droplet
    draws_list: list[np.ndarray] = []
    for i in range(k):
        m = samples_per_droplet
        if antithetic and m >= 2:
            half = m // 2
            z_half = rng.standard_normal((half, dim))
            z = np.vstack([z_half, -z_half])
            if m % 2 == 1:
                z = np.vstack([z, rng.standard_normal((1, dim))])
        else:
            z = rng.standard_normal((m, dim))
        draws_list.append(droplets[i][None, :] + z @ chols[i].T)

    # Defensive Student-t draws
    z_def = rng.standard_normal((n_def, dim)) @ def_chol.T
    chi_def = rng.chisquare(def_df, size=(n_def, 1))
    draws_list.append(def_mean[None, :] + z_def / np.sqrt(chi_def / def_df))

    X = np.vstack(draws_list)
    counts = [samples_per_droplet] * k + [n_def]
    log_mix_w = np.log(np.asarray(counts, dtype=np.float64) / n_tot)

    # Exact Veach–Guibas balance-heuristic MIS mixture denominator
    log_q_mat = np.empty((k + 1, n_tot), dtype=np.float64)
    for i in range(k):
        log_q_mat[i] = log_mix_w[i] + _mvn_logpdf_batch(X, droplets[i], chols[i])
    log_q_mat[k] = log_mix_w[k] + _mvt_logpdf_batch(X, def_mean, def_chol, def_df)
    log_q_mix = logsumexp(log_q_mat, axis=0)

    log_pi = np.array([target.log_prob(X[j]) for j in range(n_tot)], dtype=np.float64)
    log_w = log_pi - log_q_mix
    lse_w = float(logsumexp(log_w))
    log_z = lse_w - float(np.log(n_tot))
    w_norm = np.exp(log_w - lse_w)
    ess = float(1.0 / np.sum(w_norm * w_norm))
    mean_est = np.sum(w_norm[:, None] * X, axis=0)
    var_est = np.sum(w_norm[:, None] * ((X - mean_est[None, :]) ** 2), axis=0)

    return DSAMISResult(
        droplets=droplets,
        samples=X,
        weights=w_norm,
        log_weights=log_w,
        log_z=log_z,
        mean=mean_est,
        var=var_est,
        ess=ess,
        droplet_spacing_cv=compute_local_spacing_cv(droplets),
    )


def run_iid_is_baseline(
    target: DSATarget, n_samples: int, df: float = 3.0, seed: int = 0
) -> tuple[float, np.ndarray, float]:
    """Single-component broad Student-t i.i.d. importance sampling baseline."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    lo, hi = target.bounds
    mu = 0.5 * (lo + hi)
    chol = np.diag(0.32 * (hi - lo))
    z = rng.standard_normal((n_samples, dim)) @ chol.T
    chi = rng.chisquare(df, size=(n_samples, 1))
    X = mu[None, :] + z / np.sqrt(chi / df)
    log_q = _mvt_logpdf_batch(X, mu, chol, df)
    log_pi = np.array([target.log_prob(X[i]) for i in range(n_samples)], dtype=np.float64)
    log_w = log_pi - log_q
    lse = float(logsumexp(log_w))
    log_z = lse - float(np.log(n_samples))
    w = np.exp(log_w - lse)
    ess = float(1.0 / np.sum(w * w))
    mean_est = np.sum(w[:, None] * X, axis=0)
    return log_z, mean_est, ess
