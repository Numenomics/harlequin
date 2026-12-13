"""[IMMUTABLE] Evaluation metrics for Bayesian inference benchmarks."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _subsample(x: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= max_samples:
        return x
    idx = rng.choice(len(x), size=max_samples, replace=False)
    return x[idx]


def sliced_wasserstein_distance(
    x: np.ndarray,
    y: np.ndarray,
    n_projections: int = 128,
    seed: int = 0,
) -> float:
    """Compute 2-Sliced Wasserstein Distance between two empirical distributions."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape[1] != y_arr.shape[1]:
        raise ValueError(f"Incompatible shapes for SWD: {x_arr.shape} vs {y_arr.shape}")

    rng = np.random.default_rng(seed)
    dim = x_arr.shape[1]
    dirs = rng.standard_normal((dim, n_projections))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12

    px = np.sort(x_arr @ dirs, axis=0)  # (Nx, P)
    py = np.sort(y_arr @ dirs, axis=0)  # (Ny, P)

    if len(x_arr) != len(y_arr):
        n_q = min(max(len(x_arr), len(y_arr)), 2000)
        q = np.linspace(0.0, 1.0, n_q)
        qx = np.quantile(px, q, axis=0)
        qy = np.quantile(py, q, axis=0)
    else:
        qx, qy = px, py

    return float(np.sqrt(np.mean((qx - qy) ** 2)))


def energy_distance(
    x: np.ndarray,
    y: np.ndarray,
    max_samples: int = 2000,
    seed: int = 0,
) -> float:
    """Compute unbiased Energy Distance between two empirical distributions."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    xs = _subsample(x_arr, max_samples, rng)
    ys = _subsample(y_arr, max_samples, rng)

    nx, ny = len(xs), len(ys)
    if nx < 2 or ny < 2:
        raise ValueError("Energy distance requires at least 2 samples per set.")

    d_xy = np.linalg.norm(xs[:, None, :] - ys[None, :, :], axis=-1)
    d_xx = np.linalg.norm(xs[:, None, :] - xs[None, :, :], axis=-1)
    d_yy = np.linalg.norm(ys[:, None, :] - ys[None, :, :], axis=-1)

    e_xy = np.mean(d_xy)
    e_xx = np.sum(d_xx) / (nx * (nx - 1))
    e_yy = np.sum(d_yy) / (ny * (ny - 1))

    return float(max(0.0, 2.0 * e_xy - e_xx - e_yy))


def mmd_rbf(
    x: np.ndarray,
    y: np.ndarray,
    max_samples: int = 1000,
    seed: int = 0,
) -> float:
    """Compute unbiased squared MMD with an RBF kernel (median heuristic bandwidth)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    xs = _subsample(x_arr, max_samples, rng)
    ys = _subsample(y_arr, max_samples, rng)

    nx, ny = len(xs), len(ys)
    if nx < 2 or ny < 2:
        raise ValueError("MMD requires at least 2 samples per set.")

    def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_norm = np.sum(a**2, axis=1, keepdims=True)
        b_norm = np.sum(b**2, axis=1, keepdims=True).T
        return np.maximum(0.0, a_norm + b_norm - 2.0 * (a @ b.T))

    d2_xx = _sq_dists(xs, xs)
    d2_yy = _sq_dists(ys, ys)
    d2_xy = _sq_dists(xs, ys)

    pooled = np.concatenate([d2_xy.ravel()])
    med = float(np.median(pooled))
    gamma = 1.0 / (2.0 * max(med, 1e-12))

    k_xx = np.exp(-gamma * d2_xx)
    k_yy = np.exp(-gamma * d2_yy)
    k_xy = np.exp(-gamma * d2_xy)

    sum_xx = (np.sum(k_xx) - np.trace(k_xx)) / (nx * (nx - 1))
    sum_yy = (np.sum(k_yy) - np.trace(k_yy)) / (ny * (ny - 1))
    sum_xy = np.mean(k_xy)

    return float(max(0.0, sum_xx + sum_yy - 2.0 * sum_xy))


def _autocorr_fft(x: np.ndarray) -> np.ndarray:
    """Compute normalized autocorrelation along axis 0 via FFT for shape (N,)."""
    n = len(x)
    x_centered = x - np.mean(x)
    var = np.var(x_centered)
    if var < 1e-15:
        return np.ones(n, dtype=np.float64)
    n_fft = 1 << (2 * n - 1).bit_length()
    fft = np.fft.rfft(x_centered, n=n_fft)
    acf = np.fft.irfft(fft * np.conj(fft), n=n_fft)[:n]
    acf /= acf[0]
    return acf


def min_ess(chains: np.ndarray) -> float:
    """Compute minimum split-ESS across all dimensions using Vehtari et al. (2021)."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, N, D) or (N, D) array, got shape {arr.shape}")

    c, n, d = arr.shape
    half = n // 2
    if half < 4:
        return float(c * n)

    # Split each chain in half -> (2*C, half, D)
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)
    m = split.shape[0]

    ess_vals = np.empty(d, dtype=np.float64)
    for j in range(d):
        s_j = split[:, :, j]  # (M, half)
        chain_means = np.mean(s_j, axis=1)
        chain_vars = np.var(s_j, axis=1, ddof=1)
        w = np.mean(chain_vars)
        if w < 1e-15:
            ess_vals[j] = float(m * half)
            continue
        b = half * np.var(chain_means, ddof=1)
        var_plus = ((half - 1.0) / half) * w + b / half

        acfs = np.array([_autocorr_fft(s_j[i]) for i in range(m)])
        rho_hat = 1.0 - (w - np.mean(chain_vars[:, None] * acfs, axis=0)) / var_plus
        rho_hat[0] = 1.0

        # Geyer's initial positive sequence
        tau = 1.0
        t = 1
        while t + 1 < half:
            pair_sum = rho_hat[t] + rho_hat[t + 1]
            if pair_sum <= 0.0:
                break
            tau += 2.0 * pair_sum
            t += 2
        tau = max(1.0, tau)
        ess_vals[j] = (m * half) / tau

    return float(np.min(ess_vals))


def pareto_khat(log_weights: np.ndarray) -> float:
    """Estimate PSIS Pareto shape k_hat (Vehtari et al. / Zhang & Stephens 2009)."""
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    if lw.size < 20:
        raise ValueError("pareto_khat requires at least 20 log-weights.")
    if not np.all(np.isfinite(lw)):
        return float("inf")

    lw = lw - np.max(lw)
    if np.allclose(lw, lw[0], rtol=0.0, atol=1e-12):
        return 0.0

    w = np.exp(lw)
    w_sorted = np.sort(w)
    s = len(w_sorted)

    m_tail = min(int(np.ceil(3.0 * np.sqrt(s))), s // 5)
    m_tail = max(m_tail, 5)
    cutoff_idx = s - m_tail - 1
    u = w_sorted[cutoff_idx]
    x = w_sorted[cutoff_idx + 1 :] - u

    # Keep positive excesses
    x = x[x > 0.0]
    n = len(x)
    if n < 5:
        # Extreme weight degeneracy: >99% of weights underflowed relative to max
        return float("inf")

    # Zhang & Stephens (2009) empirical Bayes GPD fit
    m_grid = 30 + int(np.floor(np.sqrt(n)))
    q25 = x[max(0, int(np.floor(n / 4.0 + 0.5)) - 1)]
    if q25 <= 1e-15:
        q25 = np.mean(x)

    j = np.arange(1, m_grid + 1, dtype=np.float64)
    theta = (1.0 / x[-1]) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * q25)

    # k_zs(theta) = -mean(log(1 - theta * x))
    prod = np.clip(1.0 - theta[:, None] * x[None, :], 1e-15, None)
    k_zs = -np.mean(np.log(prod), axis=1)

    # Profile log-likelihood
    # Avoid division by zero if k_zs ~ 0
    valid = np.abs(k_zs) > 1e-12
    log_lik = np.full(m_grid, -np.inf, dtype=np.float64)
    log_lik[valid] = n * (np.log(theta[valid] / k_zs[valid]) + k_zs[valid] - 1.0)
    if not np.any(np.isfinite(log_lik)):
        return 0.0

    log_lik -= np.max(log_lik)
    weights = np.exp(log_lik)
    weights /= np.sum(weights)

    k_hat = float(-np.sum(weights * k_zs))
    return k_hat


def is_ess(log_weights: np.ndarray) -> float:
    """Compute Effective Sample Size of importance weights from log-weights."""
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    lw_norm = lw - logsumexp(lw)
    w = np.exp(lw_norm)
    return float(1.0 / np.sum(w**2))


def mode_weight_tvd(
    samples: np.ndarray,
    mode_centers: np.ndarray,
    true_weights: np.ndarray,
) -> float:
    """Compute Total Variation Distance between empirical and true mode weights."""
    s = np.asarray(samples, dtype=np.float64)
    centers = np.asarray(mode_centers, dtype=np.float64)
    tw = np.asarray(true_weights, dtype=np.float64)
    tw = tw / np.sum(tw)

    # Nearest mode center per sample
    dists = np.linalg.norm(s[:, None, :] - centers[None, :, :], axis=-1)
    labels = np.argmin(dists, axis=1)
    counts = np.bincount(labels, minlength=len(centers)).astype(np.float64)
    emp_weights = counts / np.sum(counts)
    return float(0.5 * np.sum(np.abs(emp_weights - tw)))


__all__ = [
    "sliced_wasserstein_distance",
    "energy_distance",
    "mmd_rbf",
    "min_ess",
    "pareto_khat",
    "is_ess",
    "mode_weight_tvd",
]
