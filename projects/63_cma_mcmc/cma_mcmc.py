"""CMA-ES covariance-adapted MCMC sampler (Project 63).

Two-phase design:
- Burn-in: adaptive preconditioned Metropolis-Hastings where the Gaussian
  proposal covariance is adapted with CMA-ES evolution-path updates
  (rank-1 + rank-mu covariance learning + step-size control).
- Sampling: frozen-covariance preconditioned Metropolis-Hastings with exact
  detailed balance (symmetric Gaussian proposal).

Derivative-free: uses only target.log_prob_batch (allow_grad=False).
"""

from __future__ import annotations

import numpy as np


def _safe_eigh(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition with a positive-definite floor."""
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-12)
    return vals, vecs


def _sqrt_factors(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vals, vecs = _safe_eigh(cov)
    sqrt_vals = np.sqrt(vals)
    invsqrt_vals = 1.0 / sqrt_vals
    sqrt_cov = (vecs * sqrt_vals) @ vecs.T
    invsqrt_cov = (vecs * invsqrt_vals) @ vecs.T
    return vals, vecs, sqrt_cov, invsqrt_cov


def _cma_update(
    x: np.ndarray,
    lp: np.ndarray,
    *,
    mean: np.ndarray,
    cov: np.ndarray,
    pc: np.ndarray,
    ps: np.ndarray,
    sigma: float,
    invsqrt_cov: np.ndarray,
    it: int,
    mu: int,
    weights: np.ndarray,
    mu_eff: float,
    cc: float,
    cs: float,
    c1: float,
    cmu: float,
    damps: float,
    chi_n: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """One CMA-ES update (rank-1 + rank-mu + step-size control)."""
    dim = mean.shape[0]
    order = np.argsort(lp)[::-1]
    selected = x[order[:mu]]

    old_mean = mean
    mean = weights @ selected
    mean_shift = (mean - old_mean) / max(sigma, 1e-12)

    # Evolution path for step-size (ps)
    ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mu_eff) * (invsqrt_cov @ mean_shift)
    ps_norm = float(np.linalg.norm(ps))

    # Stall indicator for rank-one update
    denom = np.sqrt(1.0 - (1.0 - cs) ** (2.0 * (it + 1)))
    hsig = float(ps_norm / max(denom, 1e-12) / chi_n < (1.4 + 2.0 / (dim + 1.0)))

    # Evolution path for covariance rank-one (pc)
    pc = (1.0 - cc) * pc + hsig * np.sqrt(cc * (2.0 - cc) * mu_eff) * mean_shift

    # Rank-mu and rank-one covariance updates
    artmp = (selected - old_mean) / max(sigma, 1e-12)
    rank_mu = (artmp.T * weights) @ artmp
    rank_one = np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * cov
    cov = (1.0 - c1 - cmu) * cov + c1 * rank_one + cmu * rank_mu
    cov = 0.5 * (cov + cov.T)

    # Step-size control
    sigma = sigma * np.exp((cs / damps) * (ps_norm / chi_n - 1.0))
    sigma = float(np.clip(sigma, 1e-4, 100.0))

    # Numerical safety
    diag = np.diag(cov)
    if not np.all(np.isfinite(cov)) or not np.isfinite(sigma) or np.any(diag <= 0):
        cov = np.eye(dim, dtype=np.float64)
        pc = np.zeros(dim, dtype=np.float64)
        ps = np.zeros(dim, dtype=np.float64)
        sigma = 0.5

    return mean, cov, pc, ps, sigma


def sample_cma_mcmc(target, seed: int = 0) -> np.ndarray:
    """Run CMA-ES covariance-adapted ensemble MCMC.

    Burn-in phase:
        Adaptive preconditioned Gaussian random-walk MH. Proposal covariance is
        updated with CMA-ES evolution paths (ps/pc), rank-1 + rank-mu covariance
        updates, and step-size control.

    Sampling phase:
        Covariance and step-size are frozen. The same symmetric preconditioned
        Gaussian MH kernel is used, giving exact detailed balance.
    """
    dim = int(target.dim)
    rng = np.random.default_rng(seed)

    n_walkers = max(32, 2 * dim)
    if n_walkers % 2 != 0:
        n_walkers += 1

    n_burn = 600
    n_keep = 400
    total = n_burn + n_keep

    # Initial ensemble (wide, target-independent)
    x = rng.normal(0.0, 1.0, size=(n_walkers, dim))
    lp = np.asarray(target.log_prob_batch(x), dtype=np.float64)

    # CMA-ES state
    mean = np.mean(x, axis=0)
    cov = np.eye(dim, dtype=np.float64)
    pc = np.zeros(dim, dtype=np.float64)
    ps = np.zeros(dim, dtype=np.float64)
    sigma = 0.5

    # CMA-ES hyperparameters (Hansen)
    mu = n_walkers // 2
    raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
    weights = raw_w / np.sum(raw_w)
    mu_eff = 1.0 / float(np.sum(weights * weights))

    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    cs = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    c1 = 2.0 / (((dim + 1.3) ** 2) + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / (((dim + 2.0) ** 2) + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = np.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    _, _, sqrt_cov, invsqrt_cov = _sqrt_factors(cov)

    # MH scaling: near-optimal for Gaussian targets in whitened coordinates.
    base_scale = 2.38 / np.sqrt(dim)

    chains = np.empty((n_walkers, n_keep, dim), dtype=np.float64)

    for it in range(total):
        # Symmetric preconditioned Gaussian RW proposal.
        # During burn-in sigma/cov adapt; during sampling they are frozen.
        z = rng.standard_normal(size=(n_walkers, dim))
        proposals = x + (base_scale * sigma) * (z @ sqrt_cov.T)

        # Small robust isotropic mixture component (also symmetric).
        mix = rng.uniform(0.0, 1.0, size=n_walkers) < 0.05
        if np.any(mix):
            n_mix = int(np.sum(mix))
            proposals[mix] = x[mix] + (0.1 / np.sqrt(dim)) * rng.standard_normal(size=(n_mix, dim))

        lp_prop = np.asarray(target.log_prob_batch(proposals), dtype=np.float64)
        log_accept = lp_prop - lp
        accept = np.log(rng.uniform(0.0, 1.0, size=n_walkers)) < log_accept
        x[accept] = proposals[accept]
        lp[accept] = lp_prop[accept]

        if it < n_burn:
            mean, cov, pc, ps, sigma = _cma_update(
                x,
                lp,
                mean=mean,
                cov=cov,
                pc=pc,
                ps=ps,
                sigma=sigma,
                invsqrt_cov=invsqrt_cov,
                it=it,
                mu=mu,
                weights=weights,
                mu_eff=mu_eff,
                cc=cc,
                cs=cs,
                c1=c1,
                cmu=cmu,
                damps=damps,
                chi_n=chi_n,
            )
            _, _, sqrt_cov, invsqrt_cov = _sqrt_factors(cov)
        elif it == n_burn:
            # Freeze factors at burn-in end (no-op safety)
            _, _, sqrt_cov, invsqrt_cov = _sqrt_factors(cov)

        if it >= n_burn:
            chains[:, it - n_burn, :] = x

    return chains
