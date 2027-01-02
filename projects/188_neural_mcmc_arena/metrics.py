"""Brutally fair MCMC & Amortized Sampler evaluation metrics and wall-clock accounting.

Includes:
- Vehtari et al. (2021) rank-normalized split-Rhat (bulk & folded tail)
- Bulk Min-ESS and Tail Min-ESS (q05/q95)
- Bias-ESS (error-adjusted ESS penalizing mean & std bias vs exact/reference draws)
- SW1 (1-Sliced Wasserstein), W2 (2-Sliced Wasserstein), Energy Distance
- Mode coverage: mode_mass_tv and missing_modes (strict zero-missing-modes gate)
- Dual cost accounting:
  - oracle_evals_per_min_ess, oracle_grads_per_min_ess
  - time_to_400_ess_ms (Online includes train+warmup+sample; Amortized reports train,
    per-dataset inference, and exact break-even dataset count K*)
  - expensive-oracle latency projection (1ms and 10ms / eval)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata


def _autocorr_fft_batch(x: np.ndarray) -> np.ndarray:
    """Vectorized normalized autocorrelation along axis 1 for shape (M, N) in ONE C FFT call."""
    m, n = x.shape
    xc = x - np.mean(x, axis=1, keepdims=True)
    var = np.var(xc, axis=1, keepdims=True)
    n_fft = 1 << (2 * n - 1).bit_length()
    fft = np.fft.rfft(xc, n=n_fft, axis=1)
    acf = np.fft.irfft(fft * np.conj(fft), n=n_fft, axis=1)[:, :n]
    denom = np.where(acf[:, :1] > 1e-15, acf[:, :1], 1.0)
    acf = acf / denom
    # Constant chains have autocorr = 1 everywhere
    return np.where(var < 1e-15, 1.0, acf)


def _rank_normalize(split_j: np.ndarray) -> np.ndarray:
    """Blom's rank-normal transformation across all split chains for 1 coordinate."""
    flat = split_j.ravel()
    s = len(flat)
    ranks = rankdata(flat, method="average")
    z = norm.ppf((ranks - 0.375) / (s + 0.25))
    return z.reshape(split_j.shape)


def _split_chains(chains: np.ndarray) -> np.ndarray:
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, N, D) or (N, D) chains, got {arr.shape}")
    c, n, d = arr.shape
    half = n // 2
    if half < 4:
        raise ValueError(f"Need at least 8 draws per chain to split; got N={n}")
    return np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)


def _rhat_and_ess_1d(split_j: np.ndarray) -> tuple[float, float]:
    """Compute split-Rhat and Geyer IPS ESS on a 2D array (M, half)."""
    m, half = split_j.shape
    chain_means = np.mean(split_j, axis=1)
    chain_vars = np.var(split_j, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    if not np.isfinite(w) or w < 1e-15:
        # Constant/frozen chains (0% acceptance) must FAIL Rhat/ESS, never falsely return (1.0, M*half)!
        return float("inf"), 0.0
    b = float(half * np.var(chain_means, ddof=1)) if m > 1 else 0.0
    var_plus = ((half - 1.0) / half) * w + b / half
    rhat = math.sqrt(max(1.0, var_plus / w))

    acfs = _autocorr_fft_batch(split_j)
    rho_hat = 1.0 - (w - np.mean(chain_vars[:, None] * acfs, axis=0)) / var_plus
    rho_hat[0] = 1.0

    # Geyer's initial positive sequence with monotone envelope
    tau = 1.0
    prev_pair = float("inf")
    t = 1
    while t + 1 < half:
        pair_sum = float(rho_hat[t] + rho_hat[t + 1])
        if pair_sum <= 0.0:
            break
        pair_sum = min(pair_sum, prev_pair)
        prev_pair = pair_sum
        tau += 2.0 * pair_sum
        t += 2
    tau = max(1.0, tau)
    ess = float(m * half) / tau
    return rhat, ess


def rank_normalized_rhat_and_ess(chains: np.ndarray) -> dict[str, float]:
    """Compute Vehtari et al. (2021) rank-normalized max split-Rhat, bulk min-ESS, and tail min-ESS."""
    split = _split_chains(chains)
    m, half, d = split.shape
    rhats = np.empty(d, dtype=np.float64)
    bulk_ess = np.empty(d, dtype=np.float64)
    tail_ess = np.empty(d, dtype=np.float64)

    for j in range(d):
        s_j = split[:, :, j]
        z_bulk = _rank_normalize(s_j)
        r_bulk, e_bulk = _rhat_and_ess_1d(z_bulk)

        med = float(np.median(s_j))
        z_folded = _rank_normalize(np.abs(s_j - med))
        r_folded, _ = _rhat_and_ess_1d(z_folded)

        # Tail ESS: min of ESS for I(x <= q05) and I(x <= q95)
        q05, q95 = np.quantile(s_j, [0.05, 0.95])
        _, e_q05 = _rhat_and_ess_1d((s_j <= q05).astype(np.float64))
        _, e_q95 = _rhat_and_ess_1d((s_j <= q95).astype(np.float64))

        rhats[j] = max(r_bulk, r_folded)
        bulk_ess[j] = e_bulk
        tail_ess[j] = min(e_q05, e_q95)

    return {
        "max_rhat": float(np.max(rhats)),
        "min_ess": float(np.min(bulk_ess)),
        "median_ess": float(np.median(bulk_ess)),
        "tail_ess": float(np.min(tail_ess)),
    }


def bias_adjusted_ess(chains: np.ndarray, ref_samples: np.ndarray, raw_min_ess: float) -> dict[str, float]:
    """Compute Bias-ESS penalizing excess mean and std bias against exact/reference draws.

    For each coordinate j:
        z_mean_j^2 = (mean_hat_j - mean_ref_j)^2 / var_ref_j
        z_std_j^2  = (std_hat_j - std_ref_j)^2 / var_ref_j
        mc_mean_floor = 1/raw_ess + 1/N_ref
        mc_std_floor  = 0.5/raw_ess + 0.5/N_ref
        excess_bias_j^2 = max(0, z_mean_j^2 - 4.0 * mc_mean_floor)
                        + 0.5 * max(0, z_std_j^2 - 4.0 * mc_std_floor)
        bias_ess = 1 / (1/raw_min_ess + max_j excess_bias_j^2)

    Unbiased chains achieve bias_ess ~ raw_min_ess; biased chains (missed mode, clipped funnel)
    collapse to bias_ess ~ 1 / bias^2 << 400!
    """
    pooled = np.asarray(chains, dtype=np.float64).reshape(-1, chains.shape[-1])
    ref = np.asarray(ref_samples, dtype=np.float64)
    n_ref = max(1, len(ref))
    mu_ref = np.mean(ref, axis=0)
    sd_ref = np.std(ref, axis=0)
    var_ref = np.maximum(sd_ref**2, 1e-12)

    mu_hat = np.mean(pooled, axis=0)
    sd_hat = np.std(pooled, axis=0)

    z_mean_sq = ((mu_hat - mu_ref) ** 2) / var_ref
    z_std_sq = ((sd_hat - sd_ref) ** 2) / var_ref
    inv_raw = 1.0 / max(raw_min_ess, 1e-9)
    mc_mean_floor = inv_raw + 1.0 / n_ref
    mc_std_floor = 0.5 * inv_raw + 0.5 / n_ref
    # Allow small 2x finite-sample fluctuation across coordinates before penalizing as true bias
    excess_mean_sq = np.maximum(0.0, z_mean_sq - 4.0 * mc_mean_floor)
    excess_std_sq = np.maximum(0.0, z_std_sq - 4.0 * mc_std_floor)
    worst_bias_sq = float(np.max(excess_mean_sq + 0.5 * excess_std_sq))

    b_ess = 1.0 / (inv_raw + worst_bias_sq)
    return {
        "bias_ess": float(b_ess),
        "max_norm_mean_err": float(np.sqrt(np.max(z_mean_sq))),
        "max_norm_std_err": float(np.sqrt(np.max(z_std_sq))),
    }


def sliced_wasserstein(
    x: np.ndarray,
    y: np.ndarray,
    p: int = 1,
    n_projections: int = 256,
    max_samples: int = 8192,
    seed: int = 0,
) -> float:
    """Compute p-Sliced Wasserstein Distance (SW1 for p=1, SW2 for p=2)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape[1] != y_arr.shape[1]:
        raise ValueError(f"Incompatible shapes for SW{p}: {x_arr.shape} vs {y_arr.shape}")

    rng = np.random.default_rng(seed)
    if len(x_arr) > max_samples:
        x_arr = x_arr[rng.choice(len(x_arr), size=max_samples, replace=False)]
    if len(y_arr) > max_samples:
        y_arr = y_arr[rng.choice(len(y_arr), size=max_samples, replace=False)]
    dim = x_arr.shape[1]
    dirs = rng.standard_normal((dim, n_projections))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12

    px = np.sort(x_arr @ dirs, axis=0)
    py = np.sort(y_arr @ dirs, axis=0)
    if len(x_arr) != len(y_arr):
        n_q = min(max(len(x_arr), len(y_arr)), 2048)

        def _interp_sorted(ps: np.ndarray, n_out: int) -> np.ndarray:
            pos = np.linspace(0.0, float(len(ps) - 1), n_out)
            lo = np.floor(pos).astype(np.int64)
            hi = np.minimum(lo + 1, len(ps) - 1)
            frac = (pos - lo)[:, None]
            return ps[lo] * (1.0 - frac) + ps[hi] * frac

        qx = _interp_sorted(px, n_q)
        qy = _interp_sorted(py, n_q)
    else:
        qx, qy = px, py

    if p == 1:
        return float(np.mean(np.abs(qx - qy)))
    return float(np.sqrt(np.mean((qx - qy) ** 2)))


def mode_coverage_metrics(
    samples: np.ndarray,
    mode_centers: np.ndarray,
    true_weights: np.ndarray,
    min_true_weight: float = 0.01,
    miss_ratio: float = 0.25,
) -> dict[str, float | int]:
    """Compute mode_mass_tv and missing_modes (zero missing modes gate)."""
    s = np.asarray(samples, dtype=np.float64)
    centers = np.asarray(mode_centers, dtype=np.float64)
    tw = np.asarray(true_weights, dtype=np.float64)
    tw = tw / np.sum(tw)

    # Chunked nearest-center assignment to keep memory small even for 64k draws x 40 modes
    counts = np.zeros(len(centers), dtype=np.float64)
    chunk = 4096
    for i in range(0, len(s), chunk):
        sub = s[i : i + chunk]
        dists = np.sum((sub[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        counts += np.bincount(labels, minlength=len(centers))
    emp_w = counts / max(1.0, float(np.sum(counts)))
    tv = float(0.5 * np.sum(np.abs(emp_w - tw)))
    active = tw >= min_true_weight
    missing = int(np.sum(emp_w[active] < (miss_ratio * tw[active])))
    return {
        "mode_mass_tv": tv,
        "missing_modes": missing,
        "n_active_modes": int(np.sum(active)),
    }


def compute_break_even_datasets(
    amortize_train_s: float,
    amortized_per_dataset_s: float,
    baseline_per_dataset_s: float,
) -> float:
    """Break-even number of datasets K* where amortized beats online baseline in total wall-clock.

    Returns float('inf') if amortized per-dataset inference is not faster than baseline.
    """
    savings = baseline_per_dataset_s - amortized_per_dataset_s
    if savings <= 1e-12:
        return float("inf")
    return float(math.ceil(amortize_train_s / savings))


@dataclass
class ArenaRunResult:
    """Complete standardized benchmark record for one (sampler, target) run."""

    sampler_name: str
    target_name: str
    regime: str  # "online" or "amortized"
    device: str
    n_chains: int
    n_draws_per_chain: int
    # Exactness & mixing
    max_rhat: float
    min_ess: float
    tail_ess: float
    bias_ess: float
    sw1: float
    w2: float
    max_norm_mean_err: float
    max_norm_std_err: float
    mode_mass_tv: float | None = None
    missing_modes: int | None = None
    # Oracle & wall-clock accounting
    oracle_eval_calls: int = 0
    oracle_grad_calls: int = 0
    train_s: float = 0.0
    warmup_s: float = 0.0
    sample_s: float = 0.0
    # Derived efficiency metrics
    evals_per_min_ess: float = float("inf")
    grads_per_min_ess: float = float("inf")
    online_time_to_400_ess_ms: float = float("inf")
    amortized_infer_time_to_400_ess_ms: float = float("inf")
    projected_1ms_oracle_time_to_400_s: float = float("inf")
    projected_10ms_oracle_time_to_400_s: float = float("inf")
    # Gates
    passed_exactness_unit: bool = True
    passed_rhat: bool = False
    passed_modes: bool = True
    passed_all_gates: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_chains(
    *,
    sampler_name: str,
    target_name: str,
    regime: str,
    device: str,
    chains: np.ndarray,
    ref_samples: np.ndarray,
    oracle_eval_calls: int,
    oracle_grad_calls: int,
    train_s: float,
    warmup_s: float,
    sample_s: float,
    mode_centers: np.ndarray | None = None,
    mode_weights: np.ndarray | None = None,
    passed_exactness_unit: bool = True,
    rhat_threshold: float = 1.01,
    extra: dict[str, Any] | None = None,
) -> ArenaRunResult:
    """Compute the full standardized ArenaRunResult from `(C, N, D)` chains and ground-truth reference."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, N, D) chains, got {arr.shape}")
    c, n, d = arr.shape
    pooled = arr.reshape(-1, d)

    if not np.all(np.isfinite(pooled)):
        return ArenaRunResult(
            sampler_name=sampler_name,
            target_name=target_name,
            regime=regime,
            device=device,
            n_chains=c,
            n_draws_per_chain=n,
            max_rhat=float("inf"),
            min_ess=0.0,
            tail_ess=0.0,
            bias_ess=0.0,
            sw1=float("inf"),
            w2=float("inf"),
            max_norm_mean_err=float("inf"),
            max_norm_std_err=float("inf"),
            oracle_eval_calls=oracle_eval_calls,
            oracle_grad_calls=oracle_grad_calls,
            train_s=train_s,
            warmup_s=warmup_s,
            sample_s=sample_s,
            passed_exactness_unit=False,
            passed_rhat=False,
            passed_modes=False,
            passed_all_gates=False,
            extra={"error": "non-finite draws", **(extra or {})},
        )

    ess_stats = rank_normalized_rhat_and_ess(arr)
    bias_stats = bias_adjusted_ess(arr, ref_samples, ess_stats["min_ess"])
    sw1 = sliced_wasserstein(pooled, ref_samples, p=1, n_projections=256, seed=0)
    w2 = sliced_wasserstein(pooled, ref_samples, p=2, n_projections=256, seed=1)

    mode_tv: float | None = None
    missing: int | None = None
    passed_modes = True
    if mode_centers is not None and mode_weights is not None:
        mc = mode_coverage_metrics(pooled, mode_centers, mode_weights)
        mode_tv = float(mc["mode_mass_tv"])
        missing = int(mc["missing_modes"])
        passed_modes = missing == 0

    eff_ess = max(bias_stats["bias_ess"], 1e-9)
    total_calls = oracle_eval_calls + oracle_grad_calls
    evals_per_ess = total_calls / eff_ess
    grads_per_ess = oracle_grad_calls / eff_ess

    # Honest Time-to-400-ESS scaling:
    # Online: training + warmup is fixed overhead, sampling scales linearly with 400 / bias_ess
    scale_400 = 400.0 / eff_ess
    online_t400_ms = (train_s + warmup_s + sample_s * scale_400) * 1000.0
    amort_infer_t400_ms = (warmup_s + sample_s * scale_400) * 1000.0

    # Projected wall-clock for expensive 1ms and 10ms / eval oracles (calls scale proportionally to 400 ESS)
    calls_for_400 = total_calls * scale_400
    proj_1ms_s = (warmup_s + sample_s * scale_400) + calls_for_400 * 1e-3
    proj_10ms_s = (warmup_s + sample_s * scale_400) + calls_for_400 * 1e-2

    passed_rhat = ess_stats["max_rhat"] <= rhat_threshold
    passed_all = bool(passed_exactness_unit and passed_rhat and passed_modes)

    return ArenaRunResult(
        sampler_name=sampler_name,
        target_name=target_name,
        regime=regime,
        device=device,
        n_chains=c,
        n_draws_per_chain=n,
        max_rhat=ess_stats["max_rhat"],
        min_ess=ess_stats["min_ess"],
        tail_ess=ess_stats["tail_ess"],
        bias_ess=bias_stats["bias_ess"],
        sw1=sw1,
        w2=w2,
        max_norm_mean_err=bias_stats["max_norm_mean_err"],
        max_norm_std_err=bias_stats["max_norm_std_err"],
        mode_mass_tv=mode_tv,
        missing_modes=missing,
        oracle_eval_calls=oracle_eval_calls,
        oracle_grad_calls=oracle_grad_calls,
        train_s=train_s,
        warmup_s=warmup_s,
        sample_s=sample_s,
        evals_per_min_ess=evals_per_ess,
        grads_per_min_ess=grads_per_ess,
        online_time_to_400_ess_ms=online_t400_ms,
        amortized_infer_time_to_400_ess_ms=amort_infer_t400_ms,
        projected_1ms_oracle_time_to_400_s=proj_1ms_s,
        projected_10ms_oracle_time_to_400_s=proj_10ms_s,
        passed_exactness_unit=passed_exactness_unit,
        passed_rhat=passed_rhat,
        passed_modes=passed_modes,
        passed_all_gates=passed_all,
        extra=extra or {},
    )
