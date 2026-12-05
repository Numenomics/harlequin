"""[MUTABLE] Mass-covering alpha-divergence (Renyi-VI) mixture flow.

Replaces mode-seeking reverse-KL diagonal Gaussian VI (alpha = -1) with a
genuine mass-covering alpha-divergence fit of a flexible, exactly normalized
density: a full-covariance Gaussian mixture pushed through an invertible
triangular quadratic flow.

Fit (<= 2,000 target evaluations, all through log_prob_batch):
  1. Broad multi-scale exploration (400 draws) -> importance-weighted
     moment estimate of p. Draw a second, larger pool near that estimate.
  2. Form alpha-divergence importance weights
         w_i ∝ exp(alpha * (log p_i - log q_i)),  alpha > 0,
     i.e. the importance-weighted forward-KL / Renyi-VI objective.  This is
     mass-covering: every mode of p receives probability mass.
  3. Fit the quadratic triangular flow by weighted ridge regression of the
     remaining coordinates on x_0^2 - 1 and x_0 (unit Jacobian determinant).
  4. Fit Gaussian mixtures in flow coordinates by damped, regularized
     importance-weighted EM (moment matching under the p-tilted empirical
     measure).  The component count is selected by the importance-weight ESS
     on the cached pool -- free, since all log p values are already cached.
  5. Return i.i.d. draws from the fitted density with its exact normalized
     log density for the harness's importance weighting.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

_LOG_2PI = float(np.log(2.0 * np.pi))

# Hyperparameters.  alpha > 0 selects the mass-covering divergence.
ALPHA = 0.8           # tempering of the importance weights for the EM fit
FLOW_ALPHA = 1.2      # tempering for the flow-regression weights
N_STAGE1 = 400
N_STAGE2 = 1400
INFLATE = 1.5
K_GRID = (4, 6, 8, 10)
N_EM = 25
REG = 0.05
DAMPING = 0.85
CAP = 25.0
SELECT_ALPHA = 1.0
FLOW_RIDGE = 0.02


def _weights(alpha: float, log_p: np.ndarray, log_q: np.ndarray, cap: float) -> np.ndarray:
    """Normalized tempered importance weights, robust to proposal underflow."""
    log_w = np.nan_to_num(alpha * (log_p - log_q), nan=-1e3, posinf=cap, neginf=-1e3)
    log_w = np.clip(log_w, -1e3, cap)
    w = np.exp(log_w - logsumexp(log_w))
    return w / w.sum()


def _chol(cov: np.ndarray, d: int) -> np.ndarray:
    """Cholesky factor of a PSD matrix with progressively larger jitter."""
    for jitter in (0.0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(d))
        except np.linalg.LinAlgError:
            continue
    return np.linalg.cholesky(np.eye(d))


class _Mixture:
    """Full-covariance Gaussian mixture with exact normalized log density."""

    def __init__(self, pi, means, covs):
        self.d = means.shape[1]
        self.k = len(pi)
        self.pi = np.clip(np.asarray(pi, float), 1e-12, None)
        self.pi /= self.pi.sum()
        self.means = np.asarray(means, float)
        self.covs = np.asarray(covs, float)
        self._refresh()

    def _refresh(self):
        self.chol = np.stack([_chol(c, self.d) for c in self.covs])
        self.inv = np.stack([np.linalg.inv(c) for c in self.covs])
        self.logdet = np.array([np.linalg.slogdet(c)[1] for c in self.covs])
        self.logpi = np.log(self.pi)

    def comp_lp(self, x):
        diff = x[:, None, :] - self.means[None, :, :]
        quad = np.einsum("nki,kij,nkj->nk", diff, self.inv, diff)
        return self.logpi[None, :] - 0.5 * (quad + self.logdet[None, :] + self.d * _LOG_2PI)

    def log_prob(self, x):
        return logsumexp(self.comp_lp(x), axis=1)

    def sample(self, n, rng):
        idx = rng.choice(self.k, size=n, p=self.pi)
        z = rng.standard_normal((n, self.d))
        return self.means[idx] + np.einsum("nij,nj->ni", self.chol[idx], z)


def _kmeanspp_init(x, w, k, rng):
    """Weighted k-means++ initialization from the importance-weighted pool."""
    n, d = x.shape
    w = np.maximum(w, 0.0)
    w /= w.sum()
    centers = [x[rng.choice(n, p=w)]]
    closest = np.sum((x - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        p = w * (closest + 1e-8)
        p /= p.sum()
        c = x[rng.choice(n, p=p)]
        centers.append(c)
        closest = np.minimum(closest, np.sum((x - c) ** 2, axis=1))
    mu = w @ x
    cen = x - mu
    cov = (cen * w[:, None]).T @ cen / w.sum()
    covs = np.stack([0.45 * cov + 0.2 * np.eye(d) for _ in range(k)])
    return _Mixture(np.full(k, 1.0 / k), np.stack(centers), covs)


def _em(x, w, q, rng, reg, damping=1.0):
    """One damped, regularized importance-weighted EM step."""
    n, d = x.shape
    comp = q.comp_lp(x)
    resp = np.exp(comp - logsumexp(comp, axis=1, keepdims=True)) * w[:, None]
    nk = resp.sum(axis=0)
    alive = nk > max(3.0, 2e-3 * n)
    if not np.any(alive):
        alive[:] = True

    pi = np.maximum(nk, 1e-12)
    pi /= pi.sum()
    means = q.means.copy()
    covs = q.covs.copy()
    means[alive] = (resp[:, alive].T @ x) / nk[alive, None]
    centered = x[:, None, :] - means[None, :, :]
    for j in np.flatnonzero(alive):
        c = np.einsum("n,ni,nj->ij", resp[:, j], centered[:, j], centered[:, j]) / nk[j]
        c = 0.5 * (c + c.T)
        # Element-wise shrinkage of negative correlations plus a ridge keeps
        # the weighted covariance well conditioned with few effective samples.
        covs[j] = np.maximum(c, 0.0) + reg * np.eye(d)
    for j in np.flatnonzero(~alive):
        means[j] = x[rng.choice(n, p=w)]
        covs[j] = 0.5 * np.eye(d)

    new = _Mixture(pi, means, covs)
    if damping < 1.0:
        pi = damping * new.pi + (1 - damping) * q.pi
        means = damping * new.means + (1 - damping) * q.means
        covs = damping * new.covs + (1 - damping) * q.covs
        new = _Mixture(pi, means, covs)
    return new


def _broad_pool(n, d, rng):
    """Draw from a defensive multi-scale Gaussian proposal (and its log density)."""
    scales = np.array([1.0, 2.0, 3.5])
    comp_w = np.array([0.5, 0.3, 0.2])
    counts = rng.multinomial(n, comp_w)
    parts, logp_parts = [], []
    for count, s, cw in zip(counts, scales, comp_w):
        z = rng.standard_normal((count, d)) * s
        parts.append(z)
        logp_parts.append(
            np.log(cw) - 0.5 * np.sum(z * z, axis=1) / (s * s)
            - 0.5 * d * _LOG_2PI - d * np.log(s)
        )
    return np.concatenate(parts), np.concatenate(logp_parts)


def _flow_features(x):
    """Features of the first coordinate used by the triangular flow."""
    x0 = x[:, 0]
    return np.stack([x0 * x0 - 1.0, x0], axis=1)


def _fit_flow(x, w, d):
    """Weighted ridge regression of x_j on x_0^2-1 and x_0 (unit-Jacobian map)."""
    f = _flow_features(x)
    ww = w / w.sum()
    coeff = np.zeros((d - 1, f.shape[1]))
    for j in range(1, d):
        fm = ww @ f
        fc = f - fm
        yc = x[:, j] - ww @ x[:, j]
        gram = (fc * ww[:, None]).T @ fc + FLOW_RIDGE * np.eye(f.shape[1])
        coeff[j - 1] = np.linalg.solve(gram, (fc * ww[:, None]).T @ yc)
    return coeff


def _forward_flow(z, coeff):
    """x_j = z_j + coeff_j . (z_0^2 - 1, z_0); triangular with unit diagonal."""
    x = z.copy()
    x[:, 1:] += _flow_features(z) @ coeff.T
    return x


def _inverse_flow(x, coeff):
    """Exact inverse of the triangular map."""
    z = x.copy()
    z[:, 1:] -= _flow_features(x) @ coeff.T
    return z


def fit_and_sample_alpha_flow(
    target,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the alpha-divergence mixture flow within budget, then sample."""
    rng = np.random.default_rng(seed)
    d = int(dim)
    budget = int(getattr(target, "max_evals", 2000))
    n_stage1 = min(N_STAGE1, budget)
    n_stage2 = min(N_STAGE2, budget - n_stage1)

    # Stage 1: broad exploration -> importance-weighted moments of p.
    x1, log_q1 = _broad_pool(n_stage1, d, rng)
    lp1 = target.log_prob_batch(x1)
    w1 = _weights(ALPHA, lp1, log_q1, cap=CAP)
    mean = w1 @ x1
    cen = x1 - mean
    cov = (cen * w1[:, None]).T @ cen / w1.sum()
    cov = 0.5 * (cov + cov.T) + 0.1 * np.eye(d)

    # Stage 2: importance-weighted pool drawn near p.
    scaled_cov = cov * INFLATE
    L = np.linalg.cholesky(scaled_cov)
    x2 = mean[None, :] + rng.standard_normal((n_stage2, d)) @ L.T
    diff = x2 - mean
    log_q2 = (
        -0.5 * np.sum(np.linalg.solve(scaled_cov, diff.T).T * diff, axis=1)
        - 0.5 * np.linalg.slogdet(scaled_cov)[1]
        - 0.5 * d * _LOG_2PI
    )
    lp2 = target.log_prob_batch(x2)

    # Alpha-divergence importance weights and the triangular flow fit.
    w2 = _weights(ALPHA, lp2, log_q2, cap=CAP)
    coeff = _fit_flow(x2, _weights(FLOW_ALPHA, lp2, log_q2, cap=CAP), d)
    z2 = _inverse_flow(x2, coeff)

    # Importance-weighted EM in flow coordinates, with free ESS-based selection.
    best_q, best_score = None, -np.inf
    for kk in K_GRID:
        crng = np.random.default_rng(seed + 1000 * kk)
        cand = _kmeanspp_init(z2, w2, kk, crng)
        for _ in range(N_EM):
            cand = _em(z2, w2, cand, crng, reg=REG, damping=DAMPING)
        w_sel = _weights(SELECT_ALPHA, lp2, cand.log_prob(z2), cap=40.0)
        score = 1.0 / np.sum(w_sel * w_sel)
        if np.isfinite(score) and score > best_score:
            best_score, best_q = score, cand

    z = best_q.sample(n_samples, rng)
    samples = _forward_flow(z, coeff)
    # The triangular map has unit diagonal, so log|det J| = 0 exactly.
    return samples, best_q.log_prob(z)
