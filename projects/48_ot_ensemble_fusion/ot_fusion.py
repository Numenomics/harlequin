"""Wasserstein-Barycenter Heterogeneous Ensemble Fusion with Exact IS Polishing (Project 48).

Fuses K heterogeneous imperfect sampler ensembles (Laplace, diagonal VI, short MALA)
by computing their Bures-Wasserstein barycenter, adapting a frozen barycenter +
ensemble Student-t mixture proposal on a separate pilot batch, and drawing fresh
i.i.d. particles for strictly unbiased Tier 2 Importance Sampling.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

_LOG_2PI = float(np.log(2.0 * np.pi))

# --- Hyperparameters ---------------------------------------------------------
REG = 1e-3             # Covariance ridge for positive-definiteness
BW_ITERS = 15          # Bures-Wasserstein barycenter fixed-point iterations
BW_GEO_T = 0.75        # Bures-Wasserstein geodesic interpolation toward pilot IS moments
NU = 16.0              # Per-component Student-t degrees of freedom
DEFENSIVE_MASS = 0.02  # Fixed mass of broad heavy-tailed defensive component
DEFENSIVE_SCALE = 3.0  # Covariance multiplier for defensive component
DEFENSIVE_NU = 4.0     # Defensive Student-t degrees of freedom
N_PILOT = 1024         # Separate pilot batch for proposal adaptation
N_FINAL = 4096         # Fresh draws from the frozen proposal for exact IS
N_SWEEPS = 10          # M-PMC mixture-weight sweeps on the pilot batch
# -----------------------------------------------------------------------------


def _sym_eigh(mat: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition with eigenvalue floor."""
    sym = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(sym)
    evals = np.maximum(evals, floor)
    return evals, evecs


def _mat_sqrt(mat: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    evals, evecs = _sym_eigh(mat, floor=floor)
    return (evecs * np.sqrt(evals)) @ evecs.T


def _mat_inv_sqrt(mat: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    evals, evecs = _sym_eigh(mat, floor=floor)
    return (evecs * (1.0 / np.sqrt(evals))) @ evecs.T


def bures_wasserstein_barycenter(
    means: list[np.ndarray],
    covs: list[np.ndarray],
    weights: np.ndarray,
    n_iters: int = BW_ITERS,
    reg: float = REG,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Bures-Wasserstein (W2) barycenter of Gaussian components.

    Solves the fixed-point equation:
        S_{k+1} = S_k^{-1/2} ( sum_j w_j (S_k^{1/2} Sigma_j S_k^{1/2})^{1/2} )^2 S_k^{-1/2}
    with barycenter mean mu_bar = sum_j w_j mu_j.
    """
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w /= np.sum(w)

    d = means[0].shape[0]
    mu_bar = np.zeros(d, dtype=np.float64)
    sigma = np.zeros((d, d), dtype=np.float64)
    for wj, mj, cj in zip(w, means, covs):
        mu_bar += wj * mj
        sigma += wj * cj
    sigma = 0.5 * (sigma + sigma.T) + reg * np.eye(d)

    for _ in range(n_iters):
        s_half = _mat_sqrt(sigma)
        s_inv_half = _mat_inv_sqrt(sigma)
        inner = np.zeros((d, d), dtype=np.float64)
        for wj, cj in zip(w, covs):
            if wj <= 0.0:
                continue
            inner += wj * _mat_sqrt(s_half @ cj @ s_half)
        sigma_next = s_inv_half @ (inner @ inner) @ s_inv_half
        sigma = 0.5 * (sigma_next + sigma_next.T) + 1e-8 * np.eye(d)

    return mu_bar, sigma


def _make_component(mu: np.ndarray, cov: np.ndarray, nu: float, reg: float = REG) -> dict:
    """Build a multivariate Student-t proposal component with cached Cholesky & precision."""
    d = mu.shape[0]
    cov_sym = 0.5 * (cov + cov.T) + reg * np.eye(d)
    evals, evecs = _sym_eigh(cov_sym, floor=reg)
    cov_pd = (evecs * evals) @ evecs.T
    chol = np.linalg.cholesky(cov_pd)
    prec = (evecs * (1.0 / evals)) @ evecs.T
    logdet = float(np.sum(np.log(evals)))
    return {
        "mu": np.asarray(mu, dtype=np.float64),
        "cov": cov_pd,
        "chol": chol,
        "prec": prec,
        "logdet": logdet,
        "nu": float(nu),
    }


def _fit_gaussian_summary(samples: np.ndarray, reg: float = REG) -> tuple[np.ndarray, np.ndarray]:
    n, d = samples.shape
    mu = np.mean(samples, axis=0)
    cov = np.cov(samples, rowvar=False) if n > 1 else np.eye(d)
    cov = np.atleast_2d(np.asarray(cov, dtype=np.float64))
    cov = 0.5 * (cov + cov.T) + reg * np.eye(d)
    return mu, cov


def _student_t_logpdf(comp: dict, x: np.ndarray) -> np.ndarray:
    d = comp["mu"].shape[0]
    nu = comp["nu"]
    diff = x - comp["mu"][None, :]
    quad = np.einsum("ij,jk,ik->i", diff, comp["prec"], diff)
    return (
        gammaln(0.5 * (nu + d))
        - gammaln(0.5 * nu)
        - 0.5 * d * np.log(nu * np.pi)
        - 0.5 * comp["logdet"]
        - 0.5 * (nu + d) * np.log1p(quad / nu)
    )


def _log_q_matrix(x: np.ndarray, comps: list[dict]) -> np.ndarray:
    return np.stack([_student_t_logpdf(c, x) for c in comps], axis=1)


def _sample_mixture(
    comps: list[dict],
    alpha: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact i.i.d. samples from the normalized Student-t mixture."""
    d = comps[0]["mu"].shape[0]
    k = len(comps)
    comp_ids = rng.choice(k, size=n_samples, p=alpha)
    out = np.empty((n_samples, d), dtype=np.float64)
    for j, comp in enumerate(comps):
        mask = comp_ids == j
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        z = rng.standard_normal(size=(cnt, d))
        u = rng.chisquare(df=comp["nu"], size=cnt)
        scale = np.sqrt(comp["nu"] / u)[:, None]
        out[mask] = comp["mu"][None, :] + (z @ comp["chol"].T) * scale
    return out


def _adapt_weights_on_pilot(
    log_q_mat: np.ndarray,
    log_p: np.ndarray,
    alpha_init: np.ndarray,
    n_adapt: int,
    n_sweeps: int,
    defensive_mass: float,
) -> np.ndarray:
    """Update mixture weights via M-PMC / IS-EM sweeps on the pilot batch."""
    alpha = alpha_init.copy()
    log_alpha = np.log(np.maximum(alpha, 1e-12))
    # Pilot IS weights are computed strictly against the TRUE pilot sampling density q_0
    log_q0 = logsumexp(log_q_mat + log_alpha[None, :], axis=1)
    log_w_pilot = log_p - log_q0
    w_pilot = np.exp(log_w_pilot - logsumexp(log_w_pilot))

    for _ in range(n_sweeps):
        log_q_cur = logsumexp(log_q_mat + log_alpha[None, :], axis=1)
        log_r = log_q_mat + log_alpha[None, :] - log_q_cur[:, None]
        r = np.exp(log_r)
        mass = (w_pilot[:, None] * r).sum(axis=0)
        adapt_mass = np.maximum(mass[:n_adapt], 1e-6)
        adapt_mass = adapt_mass / float(adapt_mass.sum()) * (1.0 - defensive_mass)
        alpha[:n_adapt] = adapt_mass
        if defensive_mass > 0.0 and alpha.size > n_adapt:
            alpha[n_adapt:] = defensive_mass / (alpha.size - n_adapt)
        alpha /= float(alpha.sum())
        log_alpha = np.log(np.maximum(alpha, 1e-12))
    return alpha


def fuse_ensembles(
    target,
    ensembles: list[np.ndarray],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fuse heterogeneous ensembles via Bures-Wasserstein barycenter + exact IS.

    Stage 1 computes the Bures-Wasserstein barycenter of the K input ensembles and
    forms an initial Student-t mixture (barycenter + K ensemble components + broad
    defensive component). A separate pilot draw from this initial mixture adapts
    the mixture weights and moves active components along the Bures-Wasserstein
    geodesic toward their IS-weighted moments.

    Stage 2 freezes the adapted proposal q_prop, draws fresh i.i.d. particles
    x ~ q_prop, and computes exact unbiased importance weights log_w = log p - log q_prop.
    """
    rng = np.random.default_rng(seed)
    k = len(ensembles)
    ens_arrays = [np.asarray(e, dtype=np.float64) for e in ensembles]
    d = ens_arrays[0].shape[1]

    # 1. Fit Gaussian summaries for each ensemble and compute their W2 barycenter
    means, covs = [], []
    for arr in ens_arrays:
        m, c = _fit_gaussian_summary(arr, reg=REG)
        means.append(m)
        covs.append(c)

    bw_mu, bw_cov = bures_wasserstein_barycenter(
        means, covs, np.full(k, 1.0 / k), n_iters=BW_ITERS, reg=REG
    )

    # Pooled defensive component
    pooled = np.vstack(ens_arrays)
    pool_mu, pool_cov = _fit_gaussian_summary(pooled, reg=REG)
    def_comp = _make_component(pool_mu, DEFENSIVE_SCALE * pool_cov, nu=DEFENSIVE_NU, reg=REG)

    # Initial proposal q_0: [BW barycenter, ensemble_1, ..., ensemble_K, defensive]
    comps_0: list[dict] = [_make_component(bw_mu, bw_cov, nu=NU, reg=REG)]
    for m, c in zip(means, covs):
        comps_0.append(_make_component(m, c, nu=NU, reg=REG))
    comps_0.append(def_comp)

    n_adapt = k + 1
    alpha_0 = np.empty(n_adapt + 1, dtype=np.float64)
    alpha_0[0] = 0.25 * (1.0 - DEFENSIVE_MASS)
    alpha_0[1:n_adapt] = 0.75 * (1.0 - DEFENSIVE_MASS) / k
    alpha_0[n_adapt] = DEFENSIVE_MASS
    alpha_0 /= float(alpha_0.sum())

    # 2. Pilot stage: draw from q_0 and adapt weights + Bures-Wasserstein geodesic moments
    x_pilot = _sample_mixture(comps_0, alpha_0, N_PILOT, rng)
    log_p_pilot = np.asarray(target.log_prob_batch(x_pilot), dtype=np.float64)
    log_q0_mat = _log_q_matrix(x_pilot, comps_0)
    log_q0 = logsumexp(log_q0_mat + np.log(alpha_0)[None, :], axis=1)
    log_w_pilot = log_p_pilot - log_q0
    w_pilot = np.exp(log_w_pilot - logsumexp(log_w_pilot))

    alpha_adapted = _adapt_weights_on_pilot(
        log_q0_mat, log_p_pilot, alpha_0, n_adapt, N_SWEEPS, DEFENSIVE_MASS
    )

    # Responsibilities under adapted weights (for per-component moment refinement)
    log_alpha_ad = np.log(np.maximum(alpha_adapted, 1e-12))
    log_q_ad = logsumexp(log_q0_mat + log_alpha_ad[None, :], axis=1)
    resp = np.exp(log_q0_mat + log_alpha_ad[None, :] - log_q_ad[:, None])

    # Refine active components along the Bures-Wasserstein geodesic toward pilot IS moments
    comps_frozen: list[dict] = []
    for j in range(n_adapt):
        wj = w_pilot * resp[:, j]
        mass_j = float(np.sum(wj))
        if mass_j > 0.08:
            wj_norm = wj / mass_j
            ess_j = 1.0 / float(np.sum(wj_norm ** 2))
            if ess_j > max(2.0 * d, 20.0):
                mu_emp = np.sum(wj_norm[:, None] * x_pilot, axis=0)
                diff = x_pilot - mu_emp[None, :]
                cov_emp = (diff.T * wj_norm[None, :]) @ diff + REG * np.eye(d)
                # Bures-Wasserstein geodesic interpolation between prior comp and pilot IS moments
                mu_ref, cov_ref = bures_wasserstein_barycenter(
                    [comps_0[j]["mu"], mu_emp],
                    [comps_0[j]["cov"], cov_emp],
                    np.array([1.0 - BW_GEO_T, BW_GEO_T]),
                    n_iters=10,
                    reg=REG,
                )
                comps_frozen.append(_make_component(mu_ref, cov_ref, nu=NU, reg=REG))
                continue
        comps_frozen.append(comps_0[j])
    comps_frozen.append(def_comp)

    # Freeze mixture weights (floor tiny weights cleanly)
    alpha_frozen = alpha_adapted.copy()
    alpha_frozen[:n_adapt] = np.maximum(alpha_frozen[:n_adapt], 1e-3)
    alpha_frozen[:n_adapt] *= (1.0 - DEFENSIVE_MASS) / float(np.sum(alpha_frozen[:n_adapt]))
    alpha_frozen[n_adapt] = DEFENSIVE_MASS
    alpha_frozen /= float(alpha_frozen.sum())
    log_alpha_frozen = np.log(alpha_frozen)

    # 3. Exact frozen-proposal IS on fresh i.i.d. particles
    particles = _sample_mixture(comps_frozen, alpha_frozen, N_FINAL, rng)
    log_p = np.asarray(target.log_prob_batch(particles), dtype=np.float64)
    log_q_mat = _log_q_matrix(particles, comps_frozen)
    log_q_mix = logsumexp(log_q_mat + log_alpha_frozen[None, :], axis=1)

    log_w = log_p - log_q_mix
    log_z_hat = float(logsumexp(log_w) - np.log(N_FINAL))
    log_w_norm = log_w - logsumexp(log_w)

    if not np.all(np.isfinite(log_w_norm)):
        log_w_norm = np.where(np.isfinite(log_w_norm), log_w_norm, -np.inf)
        if not np.any(np.isfinite(log_w_norm)):
            log_w_norm = np.full(N_FINAL, -np.log(N_FINAL))
        else:
            log_w_norm = log_w_norm - logsumexp(log_w_norm)
    if not np.isfinite(log_z_hat):
        log_z_hat = 0.0

    return particles, log_w_norm, log_z_hat
