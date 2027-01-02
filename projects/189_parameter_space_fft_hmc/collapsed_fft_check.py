"""Feasibility check for Sub-Mechanisms 2 & 3 of harlequin#83:
- Sub-Mechanism 2: FFT Convolution / Characteristic-Function Marginalization
  (m-fold sum of independent non-Gaussian latents vs Gauss-Legendre / Monte Carlo).
- Sub-Mechanism 3: 1D Split-Step FFT Propagation on Collapsed Non-Gaussian Cores
  (Strang imaginary-time Trotter FFT vs Gauss-Legendre quadrature & SqueezeRejection1D).

Designed to give a ruthlessly honest verdict on whether FFT beats simple quadrature.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.fft
import scipy.integrate
import scipy.special
import scipy.stats


@dataclass
class ConvolutionBenchRow:
    m_terms: int
    method: str
    l1_error: float
    linf_error: float
    wall_ms: float


@dataclass
class CollapsedCoreBenchRow:
    target_name: str
    method: str
    log_z_err: float
    mean_err: float
    wall_ms: float
    n_evals: int


# ---------------------------------------------------------------------------
# Sub-Mechanism 2: Exact FFT Convolution / Characteristic-Function Marginalization
# ---------------------------------------------------------------------------


def benchmark_fft_convolution(
    alpha: float = 2.5,
    rate: float = 1.5,
    m_list: tuple[int, ...] = (2, 4, 8, 16),
    n_grid: int = 2048,
    x_max: float = 60.0,
) -> list[ConvolutionBenchRow]:
    """Compare m-fold FFT convolution vs Gauss-Legendre quadrature (m=2) and MC
    on Y = X_1 + ... + X_m with X_j ~ Gamma(alpha, rate) -> exact Gamma(m*alpha, rate)."""
    rows: list[ConvolutionBenchRow] = []
    dx = x_max / n_grid
    x = np.arange(n_grid, dtype=np.float64) * dx
    # Midpoint-shifted or endpoint PDF on [0, x_max)
    p1 = scipy.stats.gamma.pdf(x, a=alpha, scale=1.0 / rate)

    for m in m_list:
        p_true = scipy.stats.gamma.pdf(x, a=m * alpha, scale=1.0 / rate)

        # 1) FFT m-fold convolution (zero-padded to avoid circular wraparound)
        n_fft = 1 << (2 * n_grid - 1).bit_length()
        t0 = time.perf_counter()
        # Time 20 repeats for stable sub-ms measurement
        reps = 20
        for _ in range(reps):
            p_hat = scipy.fft.rfft(p1 * dx, n=n_fft)
            pm_fft = scipy.fft.irfft(p_hat**m, n=n_fft)[:n_grid] / dx
        t_fft = (time.perf_counter() - t0) * 1e3 / reps
        l1_fft = float(np.sum(np.abs(pm_fft - p_true)) * dx)
        linf_fft = float(np.max(np.abs(pm_fft - p_true)))
        rows.append(ConvolutionBenchRow(m, "fft_convolution", l1_fft, linf_fft, t_fft))

        # 2) Gauss-Legendre quadrature (direct 1D integral for m=2; nested infeasible for m>=4)
        if m == 2:
            gl_x, gl_w = np.polynomial.legendre.leggauss(64)
            # Evaluate on 256 probe points (same grid sub-sampled for cost fairness)
            eval_mask = (x > 0.05) & (x < 30.0)
            x_eval = x[eval_mask]
            t0 = time.perf_counter()
            # Vectorized GL on [0, y] for each y in x_eval
            u = 0.5 * x_eval[:, None] * (gl_x[None, :] + 1.0)
            jac = 0.5 * x_eval[:, None]
            f1 = scipy.stats.gamma.pdf(u, a=alpha, scale=1.0 / rate)
            f2 = scipy.stats.gamma.pdf(x_eval[:, None] - u, a=alpha, scale=1.0 / rate)
            pm_gl = np.sum(jac * gl_w[None, :] * f1 * f2, axis=1)
            t_gl = (time.perf_counter() - t0) * 1e3
            p_true_eval = p_true[eval_mask]
            l1_gl = float(np.sum(np.abs(pm_gl - p_true_eval)) * dx)
            linf_gl = float(np.max(np.abs(pm_gl - p_true_eval)))
            rows.append(ConvolutionBenchRow(m, "gauss_legendre_64", l1_gl, linf_gl, t_gl))

        # 3) Monte Carlo KDE/histogram baseline (N=50,000 draws)
        rng = np.random.default_rng(123 + m)
        t0 = time.perf_counter()
        draws = np.sum(rng.gamma(shape=alpha, scale=1.0 / rate, size=(50_000, m)), axis=1)
        hist, _ = np.histogram(draws, bins=np.append(x, x[-1] + dx), density=True)
        t_mc = (time.perf_counter() - t0) * 1e3
        l1_mc = float(np.sum(np.abs(hist - p_true)) * dx)
        linf_mc = float(np.max(np.abs(hist - p_true)))
        rows.append(ConvolutionBenchRow(m, "mc_50k_hist", l1_mc, linf_mc, t_mc))

    return rows


# ---------------------------------------------------------------------------
# Sub-Mechanism 3: 1D Split-Step FFT vs Gauss-Legendre & SqueezeRejection1D
# ---------------------------------------------------------------------------


def _make_bimodal_1d() -> tuple[str, Callable[[np.ndarray], np.ndarray], tuple[float, float], float, float]:
    """Asymmetric 1D bimodal mixture: 0.35 N(-2.2, 0.7^2) + 0.65 N(1.8, 0.9^2), unnormalized by +1.5."""
    log_c = 1.5

    def log_unnorm(x: np.ndarray) -> np.ndarray:
        t1 = np.log(0.35) - 0.5 * np.log(2.0 * np.pi * 0.7**2) - 0.5 * ((x + 2.2) / 0.7) ** 2
        t2 = np.log(0.65) - 0.5 * np.log(2.0 * np.pi * 0.9**2) - 0.5 * ((x - 1.8) / 0.9) ** 2
        return log_c + np.logaddexp(t1, t2)

    true_log_z = log_c
    true_mean = 0.35 * (-2.2) + 0.65 * 1.8
    return "bimodal_1d", log_unnorm, (-9.0, 9.0), true_log_z, true_mean


def _make_log_gamma_1d() -> tuple[str, Callable[[np.ndarray], np.ndarray], tuple[float, float], float, float]:
    """Skewed 1D log-Gamma: x = log(G), G ~ Gamma(shape=2.0, rate=1.0), unnormalized by -0.7."""
    shape = 2.0
    log_c = -0.7

    def log_unnorm(x: np.ndarray) -> np.ndarray:
        return log_c + shape * x - np.exp(x) - scipy.special.gammaln(shape)

    true_log_z = log_c
    true_mean = float(scipy.special.digamma(shape))
    return "log_gamma_1d", log_unnorm, (-12.0, 5.0), true_log_z, true_mean


def _split_step_fft_1d(
    log_unnorm: Callable[[np.ndarray], np.ndarray],
    domain: tuple[float, float],
    n_grid: int = 512,
    n_steps: int = 200,
    dt: float = 0.05,
) -> tuple[float, float, float, int]:
    """Imaginary-time Witten-Laplacian / Fokker-Planck Strang split-step FFT.

    Evolves psi(x, t) under H = -1/2 d^2/dx^2 + V_W(x) where the Witten potential
    V_W(x) = 1/8 (U'(x))^2 - 1/4 U''(x) has exact ground state psi_0(x) propto exp(-U(x)/2)
    with ground eigenvalue E_0 = 0.
    """
    a, b = domain
    dx = (b - a) / n_grid
    x = a + (np.arange(n_grid) + 0.5) * dx
    k = 2.0 * np.pi * scipy.fft.fftfreq(n_grid, d=dx)

    t0 = time.perf_counter()
    # Evaluate U = -log_unnorm and finite-diff derivatives for Witten potential
    eps_fd = 1e-4
    u_mid = -log_unnorm(x)
    u_p = -log_unnorm(x + eps_fd)
    u_m = -log_unnorm(x - eps_fd)
    n_evals = 3 * n_grid
    u_prime = (u_p - u_m) / (2.0 * eps_fd)
    u_double = (u_p - 2.0 * u_mid + u_m) / (eps_fd**2)
    v_witten = np.clip(0.125 * u_prime**2 - 0.25 * u_double, -20.0, 200.0)

    half_v = np.exp(-0.5 * dt * v_witten)
    kin_k = np.exp(-0.5 * dt * (k**2))

    # Start from broad Gaussian wavepacket
    mid = 0.5 * (a + b)
    psi = np.exp(-0.5 * ((x - mid) / (0.25 * (b - a))) ** 2)
    psi /= np.sqrt(np.sum(psi**2) * dx)

    for _ in range(n_steps):
        psi = half_v * psi
        psi = scipy.fft.ifft(kin_k * scipy.fft.fft(psi)).real
        psi = half_v * psi
        norm = np.sqrt(np.sum(psi**2) * dx)
        if norm > 0.0:
            psi /= norm

    density = psi**2
    density /= np.sum(density) * dx
    # Estimate log_Z via bridge ratio on high-mass support (avoiding tail division by 0)
    mask = density > 1e-4 * np.max(density)
    # log_unnorm(x) - log(density(x)) == log_Z on support
    log_z_est = float(np.sum(density[mask] * (-u_mid[mask] - np.log(density[mask]))) / np.sum(density[mask]))
    mean_est = float(np.sum(x * density) * dx)
    wall_ms = (time.perf_counter() - t0) * 1e3
    return log_z_est, mean_est, wall_ms, n_evals


def _gauss_legendre_1d(
    log_unnorm: Callable[[np.ndarray], np.ndarray],
    domain: tuple[float, float],
    n_nodes: int = 64,
) -> tuple[float, float, float, int]:
    """Direct 64-point Gauss-Legendre quadrature on [a, b]."""
    a, b = domain
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    x = 0.5 * (b - a) * nodes + 0.5 * (a + b)
    w = 0.5 * (b - a) * weights

    t0 = time.perf_counter()
    reps = 50
    for _ in range(reps):
        lu = log_unnorm(x)
        lu_max = float(np.max(lu))
        unnorm = np.exp(lu - lu_max)
        z_shift = float(np.sum(w * unnorm))
        log_z = lu_max + np.log(z_shift)
        mean = float(np.sum(w * unnorm * x) / z_shift)
    wall_ms = (time.perf_counter() - t0) * 1e3 / reps
    return log_z, mean, wall_ms, n_nodes


def _squeeze_rejection_1d(
    log_unnorm: Callable[[np.ndarray], np.ndarray],
    domain: tuple[float, float],
    n_grid: int = 64,
    n_samples: int = 4000,
    seed: int = 0,
) -> tuple[float, float, float, int]:
    """Piecewise-linear envelope + exact rejection / importance squeeze on 1D grid."""
    a, b = domain
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    grid = np.linspace(a, b, n_grid)
    lu = log_unnorm(grid)
    n_evals = n_grid
    # Trapezoidal proposal on grid + exact importance/rejection correction
    lu_max = float(np.max(lu))
    p_grid = np.exp(lu - lu_max)
    dx = grid[1] - grid[0]
    seg_mass = 0.5 * (p_grid[:-1] + p_grid[1:]) * dx
    total_mass = float(np.sum(seg_mass))
    cdf = np.concatenate([[0.0], np.cumsum(seg_mass) / total_mass])
    # Inverse-CDF sample from piecewise-linear envelope + exact IS correction
    u = rng.uniform(size=n_samples)
    idx = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, n_grid - 2)
    t_frac = (u - cdf[idx]) / np.maximum(cdf[idx + 1] - cdf[idx], 1e-30)
    # Linear interpolation within cell (uniform-in-cell proposal for simple exact log_q)
    x_samp = grid[idx] + t_frac * dx
    # Exact density of piecewise-constant cell sampling
    log_q = np.log(seg_mass[idx] / (total_mass * dx))
    lu_samp = log_unnorm(x_samp)
    n_evals += n_samples
    lw = lu_samp - log_q
    lw_max = float(np.max(lw))
    log_z = lw_max + np.log(np.mean(np.exp(lw - lw_max)))
    w_norm = np.exp(lw - lw_max)
    w_norm /= np.sum(w_norm)
    mean = float(np.sum(w_norm * x_samp))
    wall_ms = (time.perf_counter() - t0) * 1e3
    return log_z, mean, wall_ms, n_evals


def benchmark_collapsed_1d_cores() -> list[CollapsedCoreBenchRow]:
    """Benchmark 1D Split-Step FFT vs Gauss-Legendre-64 vs Squeeze/Piecewise-IS."""
    rows: list[CollapsedCoreBenchRow] = []
    for name, fn, domain, true_lz, true_mean in (_make_bimodal_1d(), _make_log_gamma_1d()):
        lz_ss, m_ss, t_ss, ev_ss = _split_step_fft_1d(fn, domain)
        rows.append(CollapsedCoreBenchRow(name, "split_step_fft_1d", abs(lz_ss - true_lz), abs(m_ss - true_mean), t_ss, ev_ss))

        lz_gl, m_gl, t_gl, ev_gl = _gauss_legendre_1d(fn, domain, n_nodes=64)
        rows.append(CollapsedCoreBenchRow(name, "gauss_legendre_64", abs(lz_gl - true_lz), abs(m_gl - true_mean), t_gl, ev_gl))

        lz_sq, m_sq, t_sq, ev_sq = _squeeze_rejection_1d(fn, domain)
        rows.append(CollapsedCoreBenchRow(name, "squeeze_piecewise_is", abs(lz_sq - true_lz), abs(m_sq - true_mean), t_sq, ev_sq))
    return rows
