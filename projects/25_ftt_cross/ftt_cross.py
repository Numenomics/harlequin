"""Baseline Functional Tensor-Train Cross (FTT-Cross): Non-negative rank-R TT.

Builds a rank-R non-negative Tensor-Train approximation of the unnormalized
target density p_tilde(x) on [-L, L]^d from zeroth-order 1D fiber evaluations
around discovered pivots (zero gradients, <= 20,000 evals), then performs exact
autoregressive sampling and importance-calibrated log Z estimation.
"""

from __future__ import annotations

import numpy as np


def fit_ftt_cross(
    no_grad_target,
    dim: int,
    bound: float = 4.0,
    n_bins: int = 24,
    rank: int = 4,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a rank-R non-negative TT density on [-bound, bound]^dim.

    Returns:
        samples: ``(n_samples, dim)`` draws in ``[-bound, bound]^dim``.
        log_q: ``(n_samples,)`` exact normalized log-densities.
        log_z_hat: Estimated log normalizing constant ``log Z``.
    """
    rng = np.random.default_rng(seed)
    edges = np.linspace(-bound, bound, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_w = float(2.0 * bound / n_bins)

    # Probe points to discover high-density pivots
    probe_pts = rng.uniform(-0.6 * bound, 0.6 * bound, size=(128, dim))
    lp_probe = np.array([float(no_grad_target.log_prob(p)) for p in probe_pts], dtype=np.float64)
    lp_shift = float(np.max(lp_probe))

    # Select R diverse pivots (greedy farthest-point among top-24 probes)
    top_idx = np.argsort(lp_probe)[-24:][::-1]
    pivots = [probe_pts[top_idx[0]]]
    for _ in range(rank - 1):
        best_i = top_idx[0]
        best_score = -1.0
        for idx in top_idx:
            d_min = min(float(np.linalg.norm(probe_pts[idx] - pv)) for pv in pivots)
            if d_min > best_score:
                best_score = d_min
                best_i = idx
        pivots.append(probe_pts[best_i])

    # Evaluate 1D conditional fibers around each pivot -> rank-R block-diagonal TT
    # cores_1d[r, k, b] = normalized bin probability for component r, dim k, bin b
    cores_1d = np.zeros((rank, dim, n_bins), dtype=np.float64)
    comp_log_z = np.zeros((rank,), dtype=np.float64)

    for r in range(rank):
        pv = pivots[r]
        lp_pv = float(no_grad_target.log_prob(pv))
        log_z_r = (1 - dim) * lp_pv
        for k in range(dim):
            fiber_lps = np.empty((n_bins,), dtype=np.float64)
            x_tmp = pv.copy()
            for b in range(n_bins):
                x_tmp[k] = centers[b]
                fiber_lps[b] = float(no_grad_target.log_prob(x_tmp))
            m = float(np.max(fiber_lps))
            w_b = np.exp(np.clip(fiber_lps - m, -60.0, 0.0)) + 1e-12
            z_1d = float(np.sum(w_b) * bin_w)
            cores_1d[r, k] = w_b / np.sum(w_b)
            log_z_r += m + np.log(z_1d)
        comp_log_z[r] = log_z_r

    # Mixture weights across the R rank-1 TT components
    lz_max = float(np.max(comp_log_z))
    mix_w = np.exp(np.clip(comp_log_z - lz_max, -50.0, 0.0))
    mix_w /= np.sum(mix_w)

    # Exact sampling from the normalized rank-R TT mixture
    samples = np.zeros((n_samples, dim), dtype=np.float64)
    log_q = np.zeros((n_samples,), dtype=np.float64)
    comp_ids = rng.choice(rank, size=n_samples, p=mix_w)

    for s in range(n_samples):
        r = int(comp_ids[s])
        bin_indices = np.empty((dim,), dtype=np.int64)
        for k in range(dim):
            b_idx = int(rng.choice(n_bins, p=cores_1d[r, k]))
            bin_indices[k] = b_idx
            samples[s, k] = rng.uniform(edges[b_idx], edges[b_idx + 1])

        # Exact mixture log_q(x) = log sum_r mix_w[r] * prod_k (cores_1d[r, k, b_k] / bin_w)
        log_comps = np.log(mix_w + 1e-300)
        for k in range(dim):
            log_comps += np.log(cores_1d[:, k, bin_indices[k]] / bin_w)
        mc = float(np.max(log_comps))
        log_q[s] = mc + np.log(np.sum(np.exp(log_comps - mc)))

    # Unbiased importance-sampling refinement of log_Z_hat using 256 draws
    n_is = min(256, n_samples)
    log_ratios = np.array(
        [float(no_grad_target.log_prob(samples[i])) - log_q[i] for i in range(n_is)],
        dtype=np.float64,
    )
    mr = float(np.max(log_ratios))
    log_z_hat = float(mr + np.log(np.mean(np.exp(log_ratios - mr))))

    return samples, log_q, log_z_hat
