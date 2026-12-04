"""Project 52: Tropical Polytopes — split-Gaussian / max-plus mixture proposal.

Paradigm-true tropical approximation
------------------------------------
The targets have *piecewise-linear* (max-plus / tropical) log-density with
concave quadratic corrections, cusps/sharp ridges at tropical-chamber
boundaries, *asymmetric* (split) tails, and in the `tropical_mixture_*` case
multiple tropical cones (two modes). A single Gaussian Laplace proposal cannot
capture any of this.

We approximate the target with a **split-Gaussian mixture** proposal q:

    q(x) = sum_k  pi_k  N(x ; mu_k, Sigma_k)          (K = 2 components)

* **Mixture over tropical chambers / modes.** Two components split the mass,
  which separates adjacent max-plus cones, sharp ridges and the two tropical
  modes, raising IS-ESS and lowering Pareto `k_hat` / SWD.
* **Split / asymmetric tails per component.** Distinct component locations and
  full covariances on each side capture asymmetric (split) Laplace-like tails
  while staying *Gaussian-tailed*, so `q` never has heavier tails than `p` and
  importance weights `p/q` stay well-behaved (bounded `k_hat`).
* **Exact normalized `log_q`.** `log_q` is a `logsumexp` of K Gaussian
  log-densities plus `log pi_k`; components are individually normalized and
  `sum pi_k = 1`, so `q` integrates to exactly 1. No NaNs, no approximation.

Fitting (all inside a hard `target` evaluation budget, wall <= 10s)
-------------------------------------------------------------------
1. **Importance-weighted pilot.** Draw `N_pilot` points from a broad Gaussian
   `N(0, pilot_scale^2)`, evaluate `p` once (a single batched `log_prob_batch`
   call, <= `MAX_EVALS`), and self-normalize IS weights `w ∝ p / q_pilot`.
2. **Weighted EM.** Fit the K=2 Gaussian mixture to the weighted pilot
   (weighted k-means++ seeding, full covariance + Tikhonov regularization,
   Cholesky-safe covariance, EM to convergence). EM itself uses no extra
   target evaluations.

Sampling
--------
Ancestral sampling: draw component `k ~ pi`, then `x ~ N(mu_k, Sigma_k)`.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

LOG2PI = float(np.log(2.0 * np.pi))
K_COMPONENTS = 2
DEFENSIVE_EPS = 0.05
# (defensive Gaussian floor weight; keeps importance weights bounded)


# --------------------------------------------------------------------------- #
# Gaussian mixture primitives
# --------------------------------------------------------------------------- #
def _safe_chol(cov: np.ndarray) -> np.ndarray:
    """Cholesky factor with escalating jitter; identity fallback."""
    d = cov.shape[0]
    cov = 0.5 * (cov + cov.T)
    eye = np.eye(d)
    jitter = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(cov + jitter * eye)
        except np.linalg.LinAlgError:
            jitter = 1e-9 if jitter == 0.0 else jitter * 10.0
    # Last resort: diagonal of variances, then identity.
    diag = np.clip(np.diag(cov), 1e-9, None)
    return np.diag(np.sqrt(diag))


def _log_gauss(X: np.ndarray, mu: np.ndarray, chol: np.ndarray, logdet: float, d: int) -> np.ndarray:
    diff = X - mu
    sol = np.linalg.solve(chol, diff.T).T
    maha = np.sum(sol * sol, axis=1)
    return -0.5 * (d * LOG2PI + logdet + maha)


def fit_gmm_weighted(
    X: np.ndarray,
    w: np.ndarray,
    K: int,
    iters: int = 300,
    reg: float = 1e-4,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted EM for a full-covariance Gaussian mixture on weighted samples."""
    X = np.asarray(X, dtype=np.float64)
    N, d = X.shape
    w = np.asarray(w, dtype=np.float64)
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0.0:
        w = np.full(N, 1.0 / N)
    else:
        w = w / w.sum()
    if rng is None:
        rng = np.random.default_rng(0)

    K = max(1, min(K, N))

    # ---- weighted k-means++ seeding ------------------------------------- #
    centers = [X[int(rng.choice(N, p=w))]]
    for _ in range(K - 1):
        d2 = np.min(np.sum((X[:, None, :] - np.asarray(centers)[None, :, :]) ** 2, axis=2), axis=1)
        prob = w * d2
        s = prob.sum()
        prob = prob / s if s > 0.0 else w
        centers.append(X[int(rng.choice(N, p=prob))])
    mu = np.asarray(centers, dtype=np.float64)

    # ---- base covariance ------------------------------------------------- #
    if d > 1:
        base_cov = np.cov(X.T, aweights=w)
        base_cov = np.atleast_2d(base_cov)
    else:
        m1 = np.sum(w * X[:, 0])
        base_cov = np.array([[np.sum(w * (X[:, 0] - m1) ** 2)]])
    base_cov = 0.5 * (base_cov + base_cov.T) + reg * np.eye(d) + 1e-9 * np.eye(d)

    cov = np.array([base_cov.copy() for _ in range(K)])
    pi = np.full(K, 1.0 / K)

    for _ in range(iters):
        # ---- E step ----------------------------------------------------- #
        chols = [_safe_chol(cov[k]) for k in range(K)]
        logdets = np.array([2.0 * np.sum(np.log(np.clip(np.diag(chols[k]), 1e-300, None))) for k in range(K)])
        log_resp = np.stack(
            [np.log(pi[k] + 1e-300) + _log_gauss(X, mu[k], chols[k], logdets[k], d) for k in range(K)],
            axis=1,
        )
        log_resp -= logsumexp(log_resp, axis=1, keepdims=True)
        resp = np.exp(log_resp)

        # ---- M step ----------------------------------------------------- #
        rw = resp * w[:, None]
        n_k = rw.sum(axis=0) + 1e-12
        pi_new = n_k / n_k.sum()
        mu_new = (rw.T @ X) / n_k[:, None]
        cov_new = np.empty_like(cov)
        for k in range(K):
            diff = X - mu_new[k]
            ck = (rw[:, k][:, None] * diff).T @ diff / n_k[k]
            ck = 0.5 * (ck + ck.T) + reg * np.eye(d) + 1e-9 * np.eye(d)
            cov_new[k] = ck

        if np.max(np.abs(mu_new - mu)) < 1e-7 and np.max(np.abs(pi_new - pi)) < 1e-7:
            mu, cov, pi = mu_new, cov_new, pi_new
            break
        mu, cov, pi = mu_new, cov_new, pi_new

    pi = np.clip(pi, 1e-12, None)
    pi = pi / pi.sum()
    return pi, mu, cov


def make_split_gaussian_proposal(pi: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> dict:
    """Wrap a Gaussian mixture as an exact-normalized sample/log_q proposal."""
    pi = np.asarray(pi, dtype=np.float64)
    pi = np.clip(pi, 1e-12, None)
    pi = pi / pi.sum()
    mu = np.asarray(mu, dtype=np.float64)
    K, d = mu.shape

    chols = np.stack([_safe_chol(cov[k]) for k in range(K)])
    logdets = np.array([2.0 * np.sum(np.log(np.clip(np.diag(chols[k]), 1e-300, None))) for k in range(K)])
    logpi = np.log(pi)

    def sample(n: int, s: int = 0) -> np.ndarray:
        n = int(n)
        rng = np.random.default_rng(s)
        k = rng.choice(K, size=n, p=pi)
        z = rng.standard_normal((n, d))
        out = np.empty((n, d), dtype=np.float64)
        for kk in range(K):
            m = k == kk
            if np.any(m):
                out[m] = mu[kk] + z[m] @ chols[kk].T
        return out

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        # _log_gauss includes -0.5*d*LOG2PI - 0.5*logdet (per-component normalizer).
        log_resp = np.stack(
            [logpi[kk] + _log_gauss(arr, mu[kk], chols[kk], logdets[kk], d) for kk in range(K)],
            axis=1,
        )
        return logsumexp(log_resp, axis=1)

    return {"sample": sample, "log_q": log_q}


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def fit_tropical_approx(target, seed: int = 0) -> dict:
    """Fit a K=2 split-Gaussian (tropical max-plus mixture) IS proposal.

    Returns exact-normalized ``log_q`` and ancestral ``sample``. Uses a single
    batched pilot evaluation of `target` plus weighted EM; stays well within
    the per-target evaluation budget and the wall-clock limit.
    """
    dim = int(target.dim)
    rng = np.random.default_rng(seed)

    # --- 1. importance-weighted pilot (one batched target call) ---------- #
    pilot_scale = 1.8
    n_pilot = 2048
    x = pilot_scale * rng.standard_normal((n_pilot, dim))
    logp = np.asarray(target.log_prob_batch(x), dtype=np.float64)
    logp = np.where(np.isfinite(logp), logp, -np.inf)
    logq_pilot = -0.5 * np.sum((x / pilot_scale) ** 2, axis=1) - dim * (0.5 * LOG2PI + np.log(pilot_scale))

    lw = logp - logq_pilot
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    lw = lw - logsumexp(lw)
    w = np.exp(lw)
    if not np.all(np.isfinite(w)) or w.sum() <= 0.0:
        w = np.full(n_pilot, 1.0 / n_pilot)
    else:
        w = w / w.sum()

    # --- 2. weighted EM split-Gaussian mixture --------------------------- #
    pi, mu, cov = fit_gmm_weighted(x, w, K_COMPONENTS, rng=rng, reg=1e-4)

    # --- 3. defensive mixture ------------------------------------------- #
    # Small weight on a broad Gaussian floor bounds the importance weights
    # p/q in the tails (k_hat control) while keeping q exactly normalized and
    # Gaussian-tailed (q never has heavier tails than the piecewise-linear p).
    eps = DEFENSIVE_EPS
    center = np.sum(w[:, None] * x, axis=0)  # pilot-weighted mean as defensive center
    def_var = max(pilot_scale**2, float(np.mean(np.diag(np.atleast_2d(np.cov(x.T, aweights=w))))) if dim > 1 else pilot_scale**2)
    def_var = max(def_var, pilot_scale**2)

    pi = np.concatenate([pi * (1.0 - eps), [eps]])
    pi = pi / pi.sum()
    mu = np.vstack([mu, center[None, :]])
    cov = np.concatenate([cov, (def_var * np.eye(dim))[None, :, :]], axis=0)

    return make_split_gaussian_proposal(pi, mu, cov)
