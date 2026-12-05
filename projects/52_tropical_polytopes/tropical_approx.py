"""Project 52: Tropical Polytopes — max-plus asymmetric-Laplace polytope mixture.

Mathematical structure
----------------------
A concave piecewise-linear (tropical / max-plus) log-density has the form

    log p(x) = -max_j (a_j^T x + b_j),

whose level sets are convex polytopes and whose tails decay exponentially with
asymmetric slopes across tropical chambers.  In a local orthogonal frame
u = (x - mu_k) Q_k, a product of 1D asymmetric Laplace densities is

    log q_k(x) = sum_i log(alpha_ki * beta_ki / (alpha_ki + beta_ki))
                 - sum_i max(alpha_ki * u_i, -beta_ki * u_i).

Its negative log-density is an exact max-plus piecewise-linear function over
2^d facets (an asymmetric tropical cross-polytope) with exact closed-form
normalizer (since |det Q_k| = 1) and exact ancestral sampling.  Mixing K
tropical polytope components captures multiple chambers, ridges, and modes.

Tail dominance for Tier 2 IS
----------------------------
Unlike Gaussian proposals (whose quadratic tails can be lighter than Laplace
or weakly-regularized max-plus targets, risking infinite IS weight variance),
asymmetric Laplace components have exact exponential tails.  Adding a small
defensive multivariate Student-t (nu = 4) component guarantees polynomial
tails that dominate both exponential and quadratic targets everywhere while
keeping log_q strictly normalized.

Two-stage adaptive fitting (within the 5,000 evaluation budget)
---------------------------------------------------------------
1. Draw N1 = 2,048 points from a broad multivariate Student-t (nu = 5) pilot
   and evaluate target.log_prob_batch once.
2. Fit a K-component asymmetric-Laplace tropical mixture via weighted EM
   (closed-form MLE for alpha, beta and weighted quantile updates for the
   cusp mu_k), selecting axis-aligned vs PCA-rotated frames by weighted
   log-likelihood.
3. Draw N2 = 2,048 points from the Stage 1 tropical mixture + defensive
   Student-t proposal, pool both stages with the Veach-Guibas balance
   heuristic (Multiple Importance Sampling), and refit the final tropical
   polytope mixture + defensive Student-t floor.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

DEFENSIVE_NU = 4.0
DEFENSIVE_EPS = 0.04
PILOT_NU = 5.0
PILOT_SCALE = 1.6
N_PILOT = 2048
N_ADAPT = 2048
K_COMPONENTS = 3


# --------------------------------------------------------------------------- #
# Exact normalized primitives: Asymmetric Laplace (tropical polytope) & Student-t
# --------------------------------------------------------------------------- #
def _safe_chol(cov: np.ndarray) -> np.ndarray:
    """Cholesky factor with escalating jitter; diagonal fallback."""
    d = cov.shape[0]
    cov = 0.5 * (cov + cov.T)
    eye = np.eye(d)
    jitter = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(cov + jitter * eye)
        except np.linalg.LinAlgError:
            jitter = 1e-8 if jitter == 0.0 else jitter * 10.0
    diag = np.clip(np.diag(cov), 1e-6, None)
    return np.diag(np.sqrt(diag))


def _log_student_t(
    X: np.ndarray,
    mu: np.ndarray,
    chol: np.ndarray,
    logdet: float,
    nu: float,
) -> np.ndarray:
    """Exact normalized multivariate Student-t log-density."""
    d = X.shape[1]
    diff = X - mu[None, :]
    sol = np.linalg.solve(chol, diff.T).T
    maha = np.sum(sol * sol, axis=1)
    log_norm = (
        gammaln(0.5 * (nu + d))
        - gammaln(0.5 * nu)
        - 0.5 * d * np.log(nu * np.pi)
        - 0.5 * logdet
    )
    return log_norm - 0.5 * (nu + d) * np.log1p(maha / nu)


def _sample_student_t(
    rng: np.random.Generator,
    n: int,
    mu: np.ndarray,
    chol: np.ndarray,
    nu: float,
) -> np.ndarray:
    d = mu.shape[0]
    z = rng.standard_normal((n, d))
    u = rng.chisquare(nu, size=n)
    scale = np.sqrt(nu / np.maximum(u, 1e-12))
    return mu[None, :] + (z @ chol.T) * scale[:, None]


def _log_asym_laplace(
    X: np.ndarray,
    mu: np.ndarray,
    Q: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """Exact normalized log-density of a rotated asymmetric-Laplace polytope.

    log q(x) = sum_i log(alpha_i * beta_i / (alpha_i + beta_i))
               - sum_i max(alpha_i * u_i, -beta_i * u_i),  u = (x - mu) @ Q.
    """
    u = (X - mu[None, :]) @ Q
    log_norm = float(np.sum(np.log(alpha * beta / (alpha + beta))))
    energy = np.maximum(alpha[None, :] * u, -beta[None, :] * u)
    return log_norm - np.sum(energy, axis=1)


def _sample_asym_laplace(
    rng: np.random.Generator,
    n: int,
    mu: np.ndarray,
    Q: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    d = mu.shape[0]
    p_pos = beta / (alpha + beta)
    is_pos = rng.random((n, d)) < p_pos[None, :]
    exp_draw = rng.exponential(1.0, size=(n, d))
    u = np.where(is_pos, exp_draw / alpha[None, :], -exp_draw / beta[None, :])
    return mu[None, :] + u @ Q.T


# --------------------------------------------------------------------------- #
# Weighted EM for Tropical Asymmetric-Laplace Mixture
# --------------------------------------------------------------------------- #
def _weighted_quantile_1d(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile of 1D array `vals` with nonnegative weights summing to 1."""
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v_s) - 1)
    return float(v_s[idx])


def _fit_al_component(
    X: np.ndarray,
    w: np.ndarray,
    mu_init: np.ndarray,
    Q: np.ndarray,
    n_inner: int = 3,
    min_scale: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form weighted MLE of (mu, alpha, beta) in frame Q."""
    d = X.shape[1]
    u_raw = X @ Q
    mu_u = mu_init @ Q

    alpha = np.ones(d, dtype=np.float64)
    beta = np.ones(d, dtype=np.float64)
    for _ in range(n_inner):
        diff = u_raw - mu_u[None, :]
        s_pos = np.sum(w[:, None] * np.maximum(diff, 0.0), axis=0) + 1e-4
        s_neg = np.sum(w[:, None] * np.maximum(-diff, 0.0), axis=0) + 1e-4
        rt_p = np.sqrt(s_pos)
        rt_n = np.sqrt(s_neg)
        denom = rt_p + rt_n
        alpha = 1.0 / np.maximum(rt_p * denom, min_scale)
        beta = 1.0 / np.maximum(rt_n * denom, min_scale)
        # Cusp update: weighted quantile at F(mu) = alpha / (alpha + beta)
        q_prob = alpha / (alpha + beta)
        for i in range(d):
            mu_u[i] = _weighted_quantile_1d(u_raw[:, i], w, float(q_prob[i]))

    # Final closed-form rate update at updated cusp
    diff = u_raw - mu_u[None, :]
    s_pos = np.sum(w[:, None] * np.maximum(diff, 0.0), axis=0) + 1e-4
    s_neg = np.sum(w[:, None] * np.maximum(-diff, 0.0), axis=0) + 1e-4
    rt_p = np.sqrt(s_pos)
    rt_n = np.sqrt(s_neg)
    denom = rt_p + rt_n
    alpha = np.clip(1.0 / (rt_p * denom), 1e-3, 1.0 / min_scale)
    beta = np.clip(1.0 / (rt_n * denom), 1e-3, 1.0 / min_scale)
    mu = mu_u @ Q.T
    return mu, alpha, beta


def _weighted_l1_kmeans_init(
    X: np.ndarray,
    w: np.ndarray,
    K: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Weighted k-medians++ seeding under the L1 (tropical) metric."""
    N = X.shape[0]
    centers = [X[int(rng.choice(N, p=w))]]
    for _ in range(K - 1):
        d1 = np.min(
            np.sum(np.abs(X[:, None, :] - np.asarray(centers)[None, :, :]), axis=2),
            axis=1,
        )
        prob = w * d1
        s = float(np.sum(prob))
        prob = prob / s if s > 0.0 else w
        centers.append(X[int(rng.choice(N, p=prob))])
    return np.asarray(centers, dtype=np.float64)


def _fit_tropical_em(
    X: np.ndarray,
    w: np.ndarray,
    K: int,
    rotate: bool,
    rng: np.random.Generator,
    max_iters: int = 35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit a K-component rotated Asymmetric-Laplace mixture by weighted EM."""
    N, d = X.shape
    w = np.clip(np.where(np.isfinite(w), w, 0.0), 0.0, None)
    w = w / np.sum(w) if np.sum(w) > 0.0 else np.full(N, 1.0 / N)

    # Global orthogonal frame if rotate=True, else identity (axis-aligned polytope)
    if rotate and d > 1:
        mean_g = np.sum(w[:, None] * X, axis=0)
        xc = X - mean_g[None, :]
        cov_g = (xc * w[:, None]).T @ xc + 1e-4 * np.eye(d)
        _, eigvecs = np.linalg.eigh(0.5 * (cov_g + cov_g.T))
        Q_global = eigvecs
    else:
        Q_global = np.eye(d, dtype=np.float64)

    mu = _weighted_l1_kmeans_init(X, w, K, rng)
    Q = np.repeat(Q_global[None, :, :], K, axis=0)
    pi = np.full(K, 1.0 / K, dtype=np.float64)

    # Initial rates from global spread
    global_mad = np.maximum(np.sum(w[:, None] * np.abs(X - np.sum(w[:, None] * X, axis=0)), axis=0), 0.1)
    alpha = np.tile(1.0 / global_mad, (K, 1))
    beta = np.tile(1.0 / global_mad, (K, 1))

    prev_ll = -np.inf
    for it in range(max_iters):
        log_resp = np.stack(
            [
                np.log(pi[k] + 1e-300) + _log_asym_laplace(X, mu[k], Q[k], alpha[k], beta[k])
                for k in range(K)
            ],
            axis=1,
        )
        log_norm = logsumexp(log_resp, axis=1, keepdims=True)
        wll = float(np.sum(w * log_norm[:, 0]))
        resp = np.exp(log_resp - log_norm)

        rw = resp * w[:, None]
        nk = np.sum(rw, axis=0) + 1e-12
        pi_new = nk / np.sum(nk)

        for k in range(K):
            wk = rw[:, k] / nk[k]
            if rotate and d > 1 and it in (3, 10) and nk[k] > 0.05:
                mk = np.sum(wk[:, None] * X, axis=0)
                xc = X - mk[None, :]
                ck = (xc * wk[:, None]).T @ xc + 1e-3 * np.eye(d)
                _, vecs = np.linalg.eigh(0.5 * (ck + ck.T))
                Q[k] = vecs
            mu[k], alpha[k], beta[k] = _fit_al_component(X, wk, mu[k], Q[k], n_inner=2)

        pi = np.clip(pi_new, 1e-6, None)
        pi = pi / np.sum(pi)

        if abs(wll - prev_ll) < 1e-5:
            break
        prev_ll = wll

    # Final weighted log-likelihood
    log_resp = np.stack(
        [
            np.log(pi[k] + 1e-300) + _log_asym_laplace(X, mu[k], Q[k], alpha[k], beta[k])
            for k in range(K)
        ],
        axis=1,
    )
    final_wll = float(np.sum(w * logsumexp(log_resp, axis=1)))
    return pi, mu, Q, alpha, beta, final_wll


def _make_tropical_proposal(
    pi_al: np.ndarray,
    mu_al: np.ndarray,
    Q_al: np.ndarray,
    alpha_al: np.ndarray,
    beta_al: np.ndarray,
    def_eps: float,
    def_mu: np.ndarray,
    def_cov: np.ndarray,
    def_nu: float = DEFENSIVE_NU,
) -> dict:
    """Build exact normalized sample/log_q for AL polytope mixture + Student-t floor."""
    pi_al = np.clip(np.asarray(pi_al, dtype=np.float64), 1e-12, None)
    pi_al = pi_al / np.sum(pi_al)
    K = len(pi_al)
    d = mu_al.shape[1]

    weights = np.concatenate([(1.0 - def_eps) * pi_al, [def_eps]])
    weights = weights / np.sum(weights)
    log_weights = np.log(weights)

    def_chol = _safe_chol(def_cov)
    def_logdet = float(2.0 * np.sum(np.log(np.clip(np.diag(def_chol), 1e-300, None))))

    def sample(n: int, s: int = 0) -> np.ndarray:
        n = int(n)
        rng = np.random.default_rng(s)
        comp = rng.choice(K + 1, size=n, p=weights)
        out = np.empty((n, d), dtype=np.float64)
        for k in range(K):
            mask = comp == k
            cnt = int(np.sum(mask))
            if cnt > 0:
                out[mask] = _sample_asym_laplace(rng, cnt, mu_al[k], Q_al[k], alpha_al[k], beta_al[k])
        mask_def = comp == K
        cnt_def = int(np.sum(mask_def))
        if cnt_def > 0:
            out[mask_def] = _sample_student_t(rng, cnt_def, def_mu, def_chol, def_nu)
        return out

    def log_q(x: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        parts = [
            log_weights[k] + _log_asym_laplace(arr, mu_al[k], Q_al[k], alpha_al[k], beta_al[k])
            for k in range(K)
        ]
        parts.append(log_weights[K] + _log_student_t(arr, def_mu, def_chol, def_logdet, def_nu))
        return logsumexp(np.stack(parts, axis=1), axis=1)

    return {"sample": sample, "log_q": log_q}


def _weighted_moments(X: np.ndarray, w: np.ndarray, min_var: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    d = X.shape[1]
    mu = np.sum(w[:, None] * X, axis=0)
    xc = X - mu[None, :]
    cov = (xc * w[:, None]).T @ xc
    cov = 0.5 * (cov + cov.T)
    diag_floor = max(min_var, float(np.mean(np.diag(cov))) * 1.5)
    cov = cov * 1.35 + 0.25 * diag_floor * np.eye(d)
    return mu, cov


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def fit_tropical_approx(target, seed: int = 0) -> dict:
    """Fit a two-stage adaptive tropical asymmetric-Laplace polytope mixture."""
    dim = int(target.dim)
    rng = np.random.default_rng(seed)

    # --- Stage 1: Heavy-tailed Student-t pilot (N_PILOT evals) ------------- #
    pilot_mu = np.zeros(dim, dtype=np.float64)
    pilot_chol = PILOT_SCALE * np.eye(dim, dtype=np.float64)
    pilot_logdet = float(2.0 * dim * np.log(PILOT_SCALE))

    x1 = _sample_student_t(rng, N_PILOT, pilot_mu, pilot_chol, PILOT_NU)
    lp1 = np.asarray(target.log_prob_batch(x1), dtype=np.float64)
    lp1 = np.where(np.isfinite(lp1), lp1, -np.inf)
    lq1 = _log_student_t(x1, pilot_mu, pilot_chol, pilot_logdet, PILOT_NU)

    lw1 = lp1 - lq1
    lw1 = lw1 - logsumexp(lw1)
    w1 = np.exp(lw1)
    w1 = w1 / np.sum(w1) if np.sum(w1) > 0.0 and np.all(np.isfinite(w1)) else np.full(N_PILOT, 1.0 / N_PILOT)

    # Fit Stage 1 tropical polytope mixture (compare axis-aligned vs rotated)
    fit_axis = _fit_tropical_em(x1, w1, K_COMPONENTS, rotate=False, rng=rng, max_iters=25)
    fit_rot = _fit_tropical_em(x1, w1, K_COMPONENTS, rotate=True, rng=rng, max_iters=25)
    best1 = fit_rot if fit_rot[5] > fit_axis[5] + 0.03 else fit_axis
    pi1, mu1, Q1, a1, b1, _ = best1
    def_mu1, def_cov1 = _weighted_moments(x1, w1, min_var=1.5)
    prop1 = _make_tropical_proposal(pi1, mu1, Q1, a1, b1, def_eps=0.08, def_mu=def_mu1, def_cov=def_cov1)

    # --- Stage 2: Adaptive tropical refinement + MIS pooling --------------- #
    x2 = prop1["sample"](N_ADAPT, int(rng.integers(0, 2**31 - 1)))
    lp2 = np.asarray(target.log_prob_batch(x2), dtype=np.float64)
    lp2 = np.where(np.isfinite(lp2), lp2, -np.inf)

    # Balance-heuristic MIS weights over pooled (x1, x2)
    X_all = np.vstack([x1, x2])
    lp_all = np.concatenate([lp1, lp2])
    lq_p = _log_student_t(X_all, pilot_mu, pilot_chol, pilot_logdet, PILOT_NU)
    lq_1 = prop1["log_q"](X_all)
    n_tot = float(N_PILOT + N_ADAPT)
    log_q_mis = np.logaddexp(np.log(N_PILOT / n_tot) + lq_p, np.log(N_ADAPT / n_tot) + lq_1)

    lw_all = lp_all - log_q_mis
    lw_all = lw_all - logsumexp(lw_all)
    w_all = np.exp(lw_all)
    w_all = (
        w_all / np.sum(w_all)
        if np.sum(w_all) > 0.0 and np.all(np.isfinite(w_all))
        else np.full(len(X_all), 1.0 / len(X_all))
    )

    # Refit final tropical polytope mixture on pooled MIS-weighted cloud
    fit_axis2 = _fit_tropical_em(X_all, w_all, K_COMPONENTS, rotate=False, rng=rng, max_iters=35)
    fit_rot2 = _fit_tropical_em(X_all, w_all, K_COMPONENTS, rotate=True, rng=rng, max_iters=35)
    best2 = fit_rot2 if fit_rot2[5] > fit_axis2[5] + 0.03 else fit_axis2
    pi2, mu2, Q2, a2, b2, _ = best2

    # Slightly broaden rates (0.95x) so exponential tails strictly dominate target cusps/tails
    a2 = a2 * 0.95
    b2 = b2 * 0.95
    def_mu2, def_cov2 = _weighted_moments(X_all, w_all, min_var=1.5)
    return _make_tropical_proposal(pi2, mu2, Q2, a2, b2, def_eps=DEFENSIVE_EPS, def_mu=def_mu2, def_cov=def_cov2)
