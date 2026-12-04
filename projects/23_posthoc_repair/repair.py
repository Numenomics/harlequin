"""Post-hoc importance-sampling proposal repair via adaptive defensive mixtures.

The mutable solver file for ``projects/23_posthoc_repair/``.  The algorithm is
target-agnostic: it only uses the supplied broken Gaussian, a bounded number of
target evaluations, and general-purpose importance-sampling diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from shared.gates import CountedTarget
from shared.metrics import is_ess, pareto_khat


# --- General algorithm hyperparameters (not target specific) -----------------
_N_ANCHOR = 100               # draws for the baseline anchor fit
_N_WIDE = 140                 # draws from the broad diagnostic pool
_INIT_INFLATE = 2.25          # variance inflation of the initial Student-t
_INIT_DF = 5.0                # tail index of the initial / anchor Student-t
_ALPHA_CAP_ANCHOR = 0.7       # shrinkage cap for the baseline anchor update
_SHRINK_PRIOR = 10.0          # ESS pseudo-count for shrinkage
_WIDE_INFLATE = 4.0           # variance inflation of the broad diagnostic pool
_WIDE_DF = 5.0                # tail index of the broad diagnostic pool
_CAND_SCALES = (1.0, 1.5, 2.0, 2.5, 3.5, 5.0)   # covariance inflation factors
_CAND_ALPHAS = (0.4, 0.7, 0.95)                 # moment-matching shrinkage caps
_CAND_DFS = (3.0, 5.0, 10.0, float("inf"))       # tail indices for candidates
_MIX_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)          # weight on improved component
_DEV_MARGIN = 0.02            # required score gain before leaving the anchor


@dataclass
class StudentTProposal:
    """Multivariate Student-t proposal distribution ``t_df(loc, scale_tril)``."""

    loc: np.ndarray
    scale_tril: np.ndarray
    inv_scale_tril: np.ndarray
    log_det_scale: float
    df: float

    @property
    def dim(self) -> int:
        return int(self.loc.shape[0])

    def sample(self, key: jax.Array, n: int) -> np.ndarray:
        k1, k2 = jax.random.split(key)
        z = np.asarray(jax.random.normal(k1, shape=(n, self.dim)), dtype=np.float64)
        if np.isinf(self.df):
            fac = 1.0
        else:
            g = np.asarray(
                jax.random.gamma(k2, self.df / 2.0, shape=(n, 1)), dtype=np.float64
            )
            chi2 = np.maximum(2.0 * g, 1e-12)
            fac = np.sqrt(self.df / chi2)
        return self.loc[None, :] + (z @ self.scale_tril.T) * fac

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        x = np.asarray(theta, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        diff = (x - self.loc[None, :]) @ self.inv_scale_tril.T
        maha2 = np.sum(diff**2, axis=-1)
        if np.isinf(self.df):
            lp = -0.5 * (self.dim * np.log(2.0 * np.pi) + 2.0 * self.log_det_scale + maha2)
        else:
            log_norm = (
                gammaln(0.5 * (self.df + self.dim))
                - gammaln(0.5 * self.df)
                - 0.5 * self.dim * np.log(self.df * np.pi)
                - self.log_det_scale
            )
            lp = log_norm - 0.5 * (self.df + self.dim) * np.log1p(maha2 / self.df)
        return lp[0] if single else lp


@dataclass
class MixtureProposal:
    """Finite normalized mixture of Student-t components."""

    components: list[StudentTProposal]
    log_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    def sample(self, key: jax.Array, n: int) -> np.ndarray:
        k_idx, k_samp = jax.random.split(key)
        idx = np.asarray(
            jax.random.categorical(k_idx, self.log_weights, shape=(n,)), dtype=np.int64
        )
        out = np.empty((n, self.components[0].dim), dtype=np.float64)
        # Fixed sample count per component avoids per-call JIT recompilation.
        pools = [
            np.asarray(comp.sample(jax.random.fold_in(k_samp, j), n), dtype=np.float64)
            for j, comp in enumerate(self.components)
        ]
        for j, comp in enumerate(self.components):
            mask = idx == j
            if np.any(mask):
                out[mask] = pools[j][mask]
        return out

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        x = np.asarray(theta, dtype=np.float64)
        lps = np.stack([c.log_prob(x) for c in self.components], axis=0)
        return logsumexp(self.log_weights[:, None] + lps, axis=0)


def _make_t(loc: np.ndarray, cov: np.ndarray, df: float) -> StudentTProposal:
    dim = int(loc.shape[0])
    cov_reg = 0.5 * (cov + cov.T) + 1e-6 * np.eye(dim)
    L = np.linalg.cholesky(cov_reg)
    inv = np.linalg.inv(L)
    log_det = float(np.sum(np.log(np.diag(L))))
    return StudentTProposal(loc=loc.copy(), scale_tril=L, inv_scale_tril=inv,
                            log_det_scale=log_det, df=df)


def _composite(log_w: np.ndarray, n: int) -> float:
    """Harness-matching diagnostic computed from IS log-weights on a pool."""
    if not np.all(np.isfinite(log_w)):
        return -1e9
    k = float(pareto_khat(log_w))
    ess = float(is_ess(log_w)) / float(n)
    return float(k < 0.5) + 0.5 * ess - 0.1 * float(np.minimum(k, 2.0))


def _moments(x: np.ndarray, log_w: np.ndarray, blend_cov: np.ndarray, alpha_cap: float):
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    m = np.sum(w[:, None] * x, axis=0)
    c = x - m[None, :]
    cov_new = (c * w[:, None]).T @ c
    ess = 1.0 / max(np.sum(w**2), 1e-300)
    alpha = max(0.15, min(alpha_cap, ess / (ess + _SHRINK_PRIOR)))
    return m, alpha * cov_new + (1.0 - alpha) * blend_cov


def repair_proposal(
    mean: np.ndarray,
    cov: np.ndarray,
    scale_tril: np.ndarray,
    target: CountedTarget,
    rng_key: jax.Array,
) -> StudentTProposal | MixtureProposal:
    """Repair a broken Gaussian by adaptive defensive scale-shape mixtures."""
    del scale_tril
    dim = int(mean.shape[0])
    budget = int(target.max_evals or 500)
    cov_reg = 0.5 * (cov + cov.T) + 1e-6 * np.eye(dim)
    k_a, k_w = jax.random.split(rng_key)

    # --- Baseline anchor component (fit from its own narrow pool) -----------
    anchor_init = _make_t(mean, _INIT_INFLATE * cov_reg, df=_INIT_DF)
    n_a = min(_N_ANCHOR, max(24, budget // 5))
    xa = np.asarray(anchor_init.sample(k_a, n_a), dtype=np.float64)
    lqa = np.asarray(anchor_init.log_prob(xa), dtype=np.float64)
    lpa = np.empty(n_a, dtype=np.float64)
    for i in range(n_a):
        lpa[i] = float(target.log_prob(jnp.asarray(xa[i])))
    lwa = lpa - lqa
    if int(np.sum(np.isfinite(lwa))) < max(10, dim + 2):
        return anchor_init
    am, acov = _moments(xa, lwa, _INIT_INFLATE * cov_reg, _ALPHA_CAP_ANCHOR)
    q_base = _make_t(am, acov, df=_INIT_DF)

    # --- Broad diagnostic pool (reaches the target tails) -------------------
    wide = _make_t(mean, _WIDE_INFLATE * cov_reg, df=_WIDE_DF)
    n_w = min(_N_WIDE, max(24, budget - target.total_calls))
    xw = np.asarray(wide.sample(k_w, n_w), dtype=np.float64)
    lqw = np.asarray(wide.log_prob(xw), dtype=np.float64)
    lpw = np.empty(n_w, dtype=np.float64)
    for i in range(n_w):
        lpw[i] = float(target.log_prob(jnp.asarray(xw[i])))
    if not np.all(np.isfinite(lpw)):
        return q_base

    log_q_base_w = np.asarray(q_base.log_prob(xw), dtype=np.float64)
    base_score = _composite(lpw - log_q_base_w, n_w)

    # --- Candidates fitted from the broad pool via IS -----------------------
    lw_w = lpw - lqw
    candidates: list[StudentTProposal] = []
    for alpha_cap in _CAND_ALPHAS:
        for scale in _CAND_SCALES:
            cm, ccov = _moments(xw, lw_w, (scale**2) * cov_reg, alpha_cap)
            for df in _CAND_DFS:
                candidates.append(_make_t(cm, ccov, df=df))
    log_q_cands = [np.asarray(c.log_prob(xw), dtype=np.float64) for c in candidates]

    # --- Select defensive mixture via IS diagnostics on the broad pool ------
    best_score, best_pi, best_idx = base_score, 0.0, 0
    for pi in _MIX_GRID[1:]:
        w0 = np.log1p(-pi) if pi < 1.0 else -np.inf
        w1 = np.log(pi) if pi > 0.0 else -np.inf
        for j, lqc in enumerate(log_q_cands):
            parts = np.stack([w0 + log_q_base_w, w1 + lqc], axis=0)
            lw = lpw - logsumexp(parts, axis=0)
            score = _composite(lw, n_w)
            if score > best_score + _DEV_MARGIN:
                best_score, best_pi, best_idx = score, pi, j

    if best_pi <= 0.0:
        return q_base
    if best_pi >= 1.0:
        return candidates[best_idx]
    return MixtureProposal(
        components=[q_base, candidates[best_idx]],
        log_weights=np.array([np.log1p(-best_pi), np.log(best_pi)], dtype=np.float64),
    )
