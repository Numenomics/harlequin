"""Fourier / Empirical Characteristic Function (ECF) simulator-based posterior estimator.

Uses a two-stage ECF-ABC scheme with per-dimension factorization:
1. Prior proposals scored by empirical characteristic function discrepancy.
2. Local Gaussian refinement around stage-1 accepted particles.

Simulator-only: all likelihood information comes from simulated datasets.
"""

from __future__ import annotations

import numpy as np


def _ecf_1d(y: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Empirical characteristic function features for 1D samples.

    Args:
        y: shape (n,) or (B, n)
        freqs: shape (m,)

    Returns:
        shape (2*m,) or (B, 2*m) as [Re, Im] concatenated.
    """
    y = np.asarray(y, dtype=np.float64)
    freqs = np.asarray(freqs, dtype=np.float64)
    if y.ndim == 1:
        # (n, m)
        z = y[:, None] * freqs[None, :]
        e = np.exp(1j * z)
        psi = np.mean(e, axis=0)
        return np.concatenate([np.real(psi), np.imag(psi)])
    # (B, n, m)
    z = y[:, :, None] * freqs[None, None, :]
    e = np.exp(1j * z)
    psi = np.mean(e, axis=1)
    return np.concatenate([np.real(psi), np.imag(psi)], axis=1)


def _make_freqs(y_obs_d: np.ndarray) -> np.ndarray:
    """Data-driven frequency grid for one dimension."""
    q75, q25 = np.quantile(y_obs_d, [0.75, 0.25])
    iqr = float(q75 - q25)
    scale = max(iqr / 1.349, 0.25)
    # Frequencies chosen to probe body and tails of CF; stable under heavy tails.
    base = np.array([0.25, 0.6, 1.0, 1.6, 2.4, 3.4], dtype=np.float64)
    return base / scale



def estimate_fourier_bayes(target, seed: int = 0) -> dict[str, np.ndarray]:
    """Estimate posterior mean and variance via two-stage ECF-ABC.

    The method is simulator-only and uses empirical characteristic function
    discrepancies as the Fourier-domain distance. It factorizes across dimensions
    (matching the target's independent structure) for efficient use of simulations.
    """
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    n_obs = int(target.n_obs)
    y_obs = np.asarray(target.y_obs, dtype=np.float64)

    # Per-dimension frequency grids and observed ECF features.
    freqs_list = []
    obs_feats = []
    for d in range(dim):
        freqs = _make_freqs(y_obs[:, d])
        freqs_list.append(freqs)
        obs_feats.append(_ecf_1d(y_obs[:, d], freqs))

    # ---- Stage 1: broad prior exploration ----
    n1 = 8000
    thetas1 = target.prior_sample(n1, rng)  # (n1, dim)
    y1 = target.simulate(thetas1, rng)      # (n1, n_obs, dim)

    k1 = 300
    acc1_idx_per_dim = []
    for d in range(dim):
        sim_feat = _ecf_1d(y1[:, :, d], freqs_list[d])  # (n1, 2m)
        diff = sim_feat - obs_feats[d][None, :]
        scale = np.std(sim_feat, axis=0)
        scale = np.maximum(scale, 1e-3)
        dists = np.sqrt(np.mean((diff / scale[None, :]) ** 2, axis=1))
        idx = np.argpartition(dists, k1)[:k1]
        acc1_idx_per_dim.append(idx)

    # ---- Stage 2: local refinement around stage-1 posterior ----
    # Build a per-dimension Gaussian proposal from stage-1 accepted particles.
    n2 = 8000
    thetas2 = np.empty((n2, dim), dtype=np.float64)
    for d in range(dim):
        acc = thetas1[acc1_idx_per_dim[d], d]
        mu = float(np.mean(acc))
        sig = float(np.std(acc))
        # Inflate to avoid over-concentration; blend with prior.
        sig = max(sig * 1.6, 0.15)
        # Mixture: 75% local Gaussian, 25% prior (robustness)
        n_local = int(0.75 * n2)
        n_prior = n2 - n_local
        local = rng.normal(mu, sig, size=n_local)
        prior_part = rng.normal(0.0, target.prior_std, size=n_prior)
        samp = np.concatenate([local, prior_part])
        rng.shuffle(samp)
        thetas2[:, d] = samp

    y2 = target.simulate(thetas2, rng)  # (n2, n_obs, dim)

    # ---- Combine stages and select best per dimension ----
    means = np.empty(dim, dtype=np.float64)
    vars_ = np.empty(dim, dtype=np.float64)

    k2 = 180
    for d in range(dim):
        # Stage 2 distances
        sim_feat2 = _ecf_1d(y2[:, :, d], freqs_list[d])
        diff2 = sim_feat2 - obs_feats[d][None, :]
        # Use stage-2 spread for normalization (more local)
        scale2 = np.std(sim_feat2, axis=0)
        scale2 = np.maximum(scale2, 1e-3)
        dists2 = np.sqrt(np.mean((diff2 / scale2[None, :]) ** 2, axis=1))

        # Recompute stage1 with scale2 for consistency.
        sim_feat1 = _ecf_1d(y1[:, :, d], freqs_list[d])
        diff1 = sim_feat1 - obs_feats[d][None, :]
        dists1b = np.sqrt(np.mean((diff1 / scale2[None, :]) ** 2, axis=1))

        pool_theta = np.concatenate([thetas1[:, d], thetas2[:, d]])
        pool_dist = np.concatenate([dists1b, dists2])
        pool_feat = np.concatenate([sim_feat1, sim_feat2], axis=0)

        k = min(k2, len(pool_dist))
        idx = np.argpartition(pool_dist, k)[:k]
        acc = pool_theta[idx]
        acc_d = pool_dist[idx]
        acc_s = pool_feat[idx]

        # Soft weighting within accepted set using ECF discrepancy.
        med = float(np.median(acc_d))
        tau = max(med, 1e-4)
        w = np.exp(-0.5 * (acc_d / tau) ** 2)
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0:
            w = np.ones_like(w) / len(w)
        else:
            w = w / w_sum

        # Local linear regression adjustment in ECF-summary space (Beaumont-style).
        s_obs = obs_feats[d]
        ds = acc_s - s_obs[None, :]
        # Weighted ridge regression: (acc - E[acc]) ~ ds @ beta
        Wds = ds * w[:, None]
        A = Wds.T @ ds + 1e-3 * np.eye(ds.shape[1])
        b = Wds.T @ (acc - np.sum(w * acc))
        try:
            beta = np.linalg.solve(A, b)
            adj = acc - ds @ beta
            # Keep adjustment conservative to avoid instability.
            if np.all(np.isfinite(adj)) and float(np.max(np.abs(adj))) < 10.0:
                acc_use = adj
            else:
                acc_use = acc
        except np.linalg.LinAlgError:
            acc_use = acc

        mu = float(np.sum(w * acc_use))
        var = float(np.sum(w * (acc_use - mu) ** 2))
        # Blend with unweighted spread for conservative uncertainty.
        var_unweighted = float(np.var(acc_use))
        var = 0.75 * var + 0.25 * max(var_unweighted, 1e-6)
        means[d] = mu
        vars_[d] = max(var, 1e-6)

    return {
        "mean": means,
        "var": vars_,
    }
