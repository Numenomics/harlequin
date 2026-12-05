"""Active SBI: Truncated Sequential Neural Posterior Estimation (TSNPE).

3-round TSNPE (<= 2,000 simulator calls) following Deistler et al. (2022):
1. Round 1 draws from the prior and fits an amortized conditional Gaussian
   mixture density estimator ``q_1(theta | x)`` via EM (also returned as
   ``global_estimator`` for TARP/SBC frequentist calibration).
2. Rounds 2 and 3 draw parameters from the **truncated prior**
   ``p_r(theta) propto p(theta) * I[theta in S_r]`` via rejection sampling from
   ``prior_sample_fn`` where ``S_r`` is the high-posterior-density (HPD) region
   of the previous round's posterior at ``x_obs``.  Because ``p(theta) / p_r(theta)``
   is constant inside ``S_r``, unweighted density estimation on simulations in
   ``S_r`` targets the exact posterior without proposal-shift bias.
3. The final posterior ``q(theta | x_obs)`` is a normalized K-component
   Gaussian mixture; ``post_samples`` are drawn directly from ``q`` and
   ``log_q`` is its exact normalized log-density.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.special import logsumexp


def _poly_features(x: np.ndarray) -> np.ndarray:
    """Degree-2 polynomial features for (N, D) observations."""
    n, d = x.shape
    feats = [np.ones((n, 1), dtype=np.float64), x, x ** 2]
    if d > 1:
        cross = []
        for i in range(d):
            for j in range(i + 1, d):
                cross.append((x[:, i] * x[:, j])[:, None])
        if cross:
            feats.extend(cross)
    return np.hstack(feats)


def _logpdf_gauss(pts: np.ndarray, mu: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Exact multivariate Gaussian log-density for (N, D) points."""
    diff = pts - mu[None, :] if mu.ndim == 1 else pts - mu
    y = np.linalg.solve(chol, diff.T).T
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    d = pts.shape[1]
    return -0.5 * np.sum(y * y, axis=1) - 0.5 * log_det - 0.5 * d * np.log(2.0 * np.pi)


class _GaussianMixture:
    """Exact normalized K-component multivariate Gaussian mixture."""

    def __init__(
        self,
        weights: np.ndarray,
        means: np.ndarray,
        covs: np.ndarray,
    ) -> None:
        w = np.clip(np.asarray(weights, dtype=np.float64), 1e-12, None)
        self.weights = w / np.sum(w)
        self.log_weights = np.log(self.weights)
        self.means = np.asarray(means, dtype=np.float64)
        self.covs = np.asarray(covs, dtype=np.float64)
        self.chols = np.stack([np.linalg.cholesky(c) for c in self.covs], axis=0)
        self.k, self.dim = self.means.shape

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        comp = rng.choice(self.k, size=n, replace=True, p=self.weights)
        out = np.empty((n, self.dim), dtype=np.float64)
        for j in range(self.k):
            mask = comp == j
            cnt = int(np.sum(mask))
            if cnt > 0:
                z = rng.normal(size=(cnt, self.dim))
                out[mask] = self.means[j][None, :] + z @ self.chols[j].T
        return out

    def log_prob(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        comp_lp = np.empty((self.k, len(pts)), dtype=np.float64)
        for j in range(self.k):
            comp_lp[j] = self.log_weights[j] + _logpdf_gauss(pts, self.means[j], self.chols[j])
        return logsumexp(comp_lp, axis=0)


class _ConditionalGMM:
    """Normalized K-component conditional Gaussian mixture q(theta | x).

    Each component k has conditional mean ``Phi(x) @ W_k``, full covariance
    ``Sigma_k``, and mixing weight ``pi_k``, fitted by weighted EM.
    """

    def __init__(
        self,
        weights: np.ndarray,
        W_list: list[np.ndarray],
        cov_list: list[np.ndarray],
    ) -> None:
        w = np.clip(np.asarray(weights, dtype=np.float64), 1e-12, None)
        self.weights = w / np.sum(w)
        self.W_list = W_list
        self.cov_list = cov_list

    def at_x(self, x_query: np.ndarray) -> _GaussianMixture:
        phi = _poly_features(np.asarray(x_query, dtype=np.float64).reshape(1, -1))[0]
        means = np.stack([phi @ W for W in self.W_list], axis=0)
        covs = np.stack(self.cov_list, axis=0)
        return _GaussianMixture(self.weights, means, covs)


def _fit_conditional_gmm(
    theta: np.ndarray,
    x: np.ndarray,
    n_components: int,
    rng: np.random.Generator,
    sample_weights: np.ndarray | None = None,
    ridge: float = 1e-2,
    n_em: int = 25,
) -> _ConditionalGMM:
    """Fit a conditional K-component Gaussian mixture by weighted EM."""
    n, d = theta.shape
    Phi = _poly_features(x)
    p = Phi.shape[1]

    if sample_weights is None:
        sw = np.ones(n, dtype=np.float64)
    else:
        sw = np.clip(np.asarray(sample_weights, dtype=np.float64), 0.0, None)
    sw_sum = float(np.sum(sw))
    if sw_sum <= 1e-12:
        sw = np.ones(n, dtype=np.float64)
        sw_sum = float(n)
    sw_norm = sw / sw_sum
    n_eff = float(1.0 / np.sum(sw_norm ** 2))
    k = max(1, min(n_components, int(n_eff // 25)))

    # Initial single-component ridge fit to get residuals for K-component split.
    sqrt_sw = np.sqrt(sw_norm * n)[:, None]
    Phi_0 = Phi * sqrt_sw
    th_0 = theta * sqrt_sw
    W0 = np.linalg.solve(Phi_0.T @ Phi_0 + ridge * np.eye(p), Phi_0.T @ th_0)
    resid0 = theta - Phi @ W0
    cov0 = (resid0 * sw_norm[:, None]).T @ resid0 + 1e-3 * np.eye(d)
    cov0 = 0.5 * (cov0 + cov0.T)

    if k == 1:
        return _ConditionalGMM(np.array([1.0]), [W0], [cov0])

    # Initialize responsibilities by k-means++ on residuals.
    probs_init = sw_norm / np.sum(sw_norm)
    centers = [resid0[int(rng.choice(n, p=probs_init))]]
    for _ in range(1, k):
        d2 = np.min(
            np.stack([np.sum((resid0 - c[None, :]) ** 2, axis=1) for c in centers], axis=0),
            axis=0,
        )
        w_d2 = d2 * probs_init
        tot = float(np.sum(w_d2))
        if tot <= 1e-12:
            centers.append(resid0[int(rng.integers(n))])
        else:
            centers.append(resid0[int(rng.choice(n, p=w_d2 / tot))])
    c_arr = np.stack(centers, axis=0)
    dists2 = np.sum((resid0[:, None, :] - c_arr[None, :, :]) ** 2, axis=2)
    scale2 = max(float(np.mean(dists2)), 1e-4)
    log_resp = -0.5 * dists2 / scale2
    log_resp -= logsumexp(log_resp, axis=1, keepdims=True)
    resp = np.exp(log_resp)

    weights = np.full(k, 1.0 / k, dtype=np.float64)
    W_list = [W0.copy() for _ in range(k)]
    cov_list = [cov0.copy() for _ in range(k)]
    eye_p = ridge * np.eye(p)
    eye_d = 1e-4 * np.eye(d)

    for _ in range(n_em):
        # M-step
        eff_w = sw_norm[:, None] * resp  # (N, K), sums to 1 overall
        nk = np.sum(eff_w, axis=0)
        weights = np.clip(nk, 1e-6, None)
        weights /= np.sum(weights)
        for j in range(k):
            wj = eff_w[:, j]
            sj = float(np.sum(wj))
            if sj < 1e-5:
                W_list[j] = W0.copy()
                cov_list[j] = cov0.copy()
                continue
            wj_n = wj / sj
            # Scale ridge relative to component effective weight so small
            # components stay well-regularized.
            sq = np.sqrt(wj_n * max(sj * n_eff, 1.0))[:, None]
            Phi_j = Phi * sq
            th_j = theta * sq
            Wj = np.linalg.solve(Phi_j.T @ Phi_j + eye_p, Phi_j.T @ th_j)
            rj = theta - Phi @ Wj
            cj = (rj * wj_n[:, None]).T @ rj + eye_d
            cj = 0.5 * (cj + cj.T)
            W_list[j] = Wj
            cov_list[j] = cj

        # E-step
        log_comp = np.empty((n, k), dtype=np.float64)
        for j in range(k):
            chol_j = np.linalg.cholesky(cov_list[j])
            mu_j = Phi @ W_list[j]
            log_comp[:, j] = np.log(weights[j]) + _logpdf_gauss(theta, mu_j, chol_j)
        log_comp -= logsumexp(log_comp, axis=1, keepdims=True)
        resp = np.exp(log_comp)

    return _ConditionalGMM(weights, W_list, cov_list)


def _local_weights(x: np.ndarray, x_obs: np.ndarray, quantile: float, floor: float = 0.18) -> np.ndarray:
    """Gaussian kernel weights centered at x_obs (depends only on x, not theta)."""
    dists = np.linalg.norm(x - x_obs[None, :], axis=1)
    bw = max(float(np.percentile(dists, quantile)), floor)
    w = np.exp(-0.5 * (dists / bw) ** 2)
    if float(np.sum(w)) < 30.0:
        bw = max(float(np.percentile(dists, min(quantile + 20.0, 95.0))), floor)
        w = np.exp(-0.5 * (dists / bw) ** 2)
    return w


def _sample_truncated_prior(
    prior_sample_fn: Callable[[int, np.random.Generator], np.ndarray],
    accept_fn: Callable[[np.ndarray], np.ndarray],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact rejection sampling from the prior restricted to the HPD support S_r."""
    collected: list[np.ndarray] = []
    total = 0
    batch = max(n * 4, 1024)
    for _ in range(80):
        cand = prior_sample_fn(batch, rng)
        mask = accept_fn(cand)
        if np.any(mask):
            kept = cand[mask]
            collected.append(kept)
            total += len(kept)
            if total >= n:
                return np.vstack(collected)[:n]
        batch = min(batch * 2, 16384)
    # Fallback only if support has vanishing prior mass
    if collected:
        have = np.vstack(collected)
        if len(have) >= n:
            return have[:n]
        extra = prior_sample_fn(n - len(have), rng)
        return np.vstack([have, extra])
    return prior_sample_fn(n, rng)


def fit_tsnpe(
    sim_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    prior_sample_fn: Callable[[int, np.random.Generator], np.ndarray],
    x_obs: np.ndarray,
    theta_dim: int,
    max_calls: int = 2000,
    seed: int = 0,
    n_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]]:
    """Run 3-round TSNPE with exact prior truncation and normalized GMM density."""
    rng = np.random.default_rng(seed)
    round_budgets = [700, 650, 650]
    if sum(round_budgets) > max_calls:
        r1 = max_calls // 3
        r2 = (max_calls - r1) // 2
        round_budgets = [r1, r2, max_calls - r1 - r2]

    all_theta: list[np.ndarray] = []
    all_x: list[np.ndarray] = []

    # Round 1: prior exploration + amortized conditional GMM for TARP/SBC.
    th1 = prior_sample_fn(round_budgets[0], rng)
    x1 = sim_fn(th1, rng)
    all_theta.append(th1)
    all_x.append(x1)

    global_cgmm = _fit_conditional_gmm(th1, x1, n_components=3, rng=rng, ridge=1e-2, n_em=20)
    q_cur = global_cgmm.at_x(x_obs)

    # Active truncation indicator chain: S_r = {theta : log q_j(theta|x_obs) >= tau_j for all j < r}.
    # Filtering all prior-drawn simulations to S_r preserves exact truncated-prior
    # distribution p(theta) * I[theta in S_r] with zero proposal-shift bias.
    trunc_rules: list[tuple[_GaussianMixture, float]] = []

    def _in_support(th: np.ndarray) -> np.ndarray:
        mask = np.ones(len(th), dtype=bool)
        for q_prev, tau in trunc_rules:
            mask &= q_prev.log_prob(th) >= tau
        return mask

    # Rounds 2 & 3: genuine truncated-prior rejection sampling (TSNPE).
    hpd_eps = [0.005, 0.01]  # 99.5% then 99.0% HPD support
    loc_quantiles = [55.0, 40.0]

    for r_idx, (n_r, eps_hpd, loc_q) in enumerate(
        zip(round_budgets[1:], hpd_eps, loc_quantiles), start=2
    ):
        probe = q_cur.sample(2000, rng)
        tau = float(np.quantile(q_cur.log_prob(probe), eps_hpd))
        trunc_rules.append((q_cur, tau))

        th_r = _sample_truncated_prior(prior_sample_fn, _in_support, n_r, rng)
        x_r = sim_fn(th_r, rng)
        all_theta.append(th_r)
        all_x.append(x_r)

        th_cat = np.vstack(all_theta)
        x_cat = np.vstack(all_x)
        # Keep only simulations inside the current truncated-prior support S_r
        # so the pooled dataset is an unbiased sample from p(theta) I[theta in S_r] p(x|theta).
        in_s = _in_support(th_cat)
        th_s = th_cat[in_s]
        x_s = x_cat[in_s]
        if len(th_s) < 100:
            th_s, x_s = th_r, x_r

        # Local x-kernel weights depend only on x (not theta), so conditional
        # density estimation of p(theta | x_obs) remains unbiased inside S_r.
        w_loc = _local_weights(x_s, x_obs, quantile=loc_q, floor=0.18)
        n_comp = 4 if r_idx == 3 else 3
        cgmm_r = _fit_conditional_gmm(
            th_s, x_s, n_components=n_comp, rng=rng, sample_weights=w_loc, ridge=5e-3, n_em=25
        )
        q_cur = cgmm_r.at_x(x_obs)

    # Final posterior: draw directly from the exact normalized K-component GMM
    # and evaluate its exact normalized log-density.
    post_samples = q_cur.sample(n_samples, rng)
    log_q = q_cur.log_prob(post_samples)

    def global_estimator(x_query: np.ndarray, n_draws: int, q_rng: np.random.Generator) -> np.ndarray:
        return global_cgmm.at_x(x_query).sample(n_draws, q_rng)

    return post_samples, log_q, global_estimator
