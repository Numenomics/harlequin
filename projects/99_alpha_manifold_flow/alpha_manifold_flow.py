"""[MUTABLE] Adaptive alpha(t)-Divergence Natural-Gradient Manifold Flow for 99_alpha_manifold_flow.

Fits a K-component full-covariance Gaussian mixture on the statistical manifold via
adaptive alpha(t)-divergence natural-gradient (mirror-descent EM) updates using a
Multiple Importance Sampling replay buffer within <= 2,000 target evaluations.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp


def _student_t_logpdf_iso(x: np.ndarray, scale: float, df: float) -> np.ndarray:
    d = x.shape[1]
    r2 = np.sum((x / scale) ** 2, axis=-1)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - d * np.log(scale)
    )
    return c - 0.5 * (df + d) * np.log1p(r2 / df)


def _sample_student_t_iso(rng: np.random.Generator, n: int, d: int, scale: float, df: float) -> np.ndarray:
    g = rng.normal(0.0, 1.0, size=(n, d))
    c2 = rng.chisquare(df, size=(n, 1))
    return scale * g / np.sqrt(c2 / df)


class _GaussianMixtureManifold:
    """K-component full-covariance Gaussian mixture with exact normalized logpdf."""

    def __init__(self, weights: np.ndarray, means: np.ndarray, covs: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.weights = self.weights / np.sum(self.weights)
        self.means = np.asarray(means, dtype=np.float64)
        self.covs = np.asarray(covs, dtype=np.float64)
        self.k, self.dim = self.means.shape
        self.chols = np.empty_like(self.covs)
        self.logdets = np.empty(self.k, dtype=np.float64)
        eye = np.eye(self.dim, dtype=np.float64)
        for j in range(self.k):
            c = 0.5 * (self.covs[j] + self.covs[j].T) + 1e-4 * eye
            self.covs[j] = c
            chol = np.linalg.cholesky(c)
            self.chols[j] = chol
            self.logdets[j] = 2.0 * float(np.sum(np.log(np.diag(chol))))

    def component_logpdfs(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        out = np.empty((n, self.k), dtype=np.float64)
        const = -0.5 * self.dim * np.log(2.0 * np.pi)
        for j in range(self.k):
            diff = x - self.means[j][None, :]
            sol = np.linalg.solve(self.chols[j], diff.T)
            quad = np.sum(sol * sol, axis=0)
            out[:, j] = const - 0.5 * self.logdets[j] - 0.5 * quad
        return out

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        comp = self.component_logpdfs(x) + np.log(np.maximum(self.weights, 1e-300))[None, :]
        return logsumexp(comp, axis=1)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.choice(self.k, size=n, p=self.weights)
        z = rng.normal(0.0, 1.0, size=(n, self.dim))
        out = np.empty((n, self.dim), dtype=np.float64)
        for j in range(self.k):
            mask = idx == j
            if np.any(mask):
                out[mask] = self.means[j][None, :] + z[mask] @ self.chols[j].T
        return out


def _init_gmm_from_weighted(
    x: np.ndarray,
    weights: np.ndarray,
    k: int,
    rng: np.random.Generator,
    cov_floor: float = 0.08,
) -> _GaussianMixtureManifold:
    """Weighted k-means++ style initialization for K-component full-covariance GMM."""
    n, d = x.shape
    w = weights / np.sum(weights)

    # Pick k centers with weighted k-means++ seeding
    centers = np.empty((k, d), dtype=np.float64)
    idx0 = int(rng.choice(n, p=w))
    centers[0] = x[idx0]
    min_d2 = np.sum((x - centers[0][None, :]) ** 2, axis=-1)
    for j in range(1, k):
        probs = w * (min_d2 + 1e-12)
        s = float(np.sum(probs))
        if s <= 0.0 or not np.isfinite(s):
            idx = int(rng.choice(n, p=w))
        else:
            idx = int(rng.choice(n, p=probs / s))
        centers[j] = x[idx]
        d2 = np.sum((x - centers[j][None, :]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)

    # Estimate global weighted variance for initial isotropic covariances
    mu_g = w @ x
    diff_g = x - mu_g[None, :]
    var_g = float(np.mean(np.sum((diff_g * diff_g) * w[:, None], axis=0)))
    init_var = max(var_g / max(k ** (1.0 / d), 1.2), cov_floor)
    covs = np.repeat((init_var * np.eye(d))[None, :, :], k, axis=0)
    pi = np.full(k, 1.0 / k, dtype=np.float64)
    return _GaussianMixtureManifold(pi, centers, covs)


def _alpha_natural_gradient_fit(
    x: np.ndarray,
    log_p: np.ndarray,
    log_q_buf: np.ndarray,
    gmm: _GaussianMixtureManifold,
    alpha_schedule: list[float],
    lr: float = 0.75,
    cov_reg: float = 0.015,
    min_weight: float = 1e-3,
) -> _GaussianMixtureManifold:
    """Run adaptive alpha(t)-divergence natural-gradient (mirror-descent EM) steps on the GMM manifold."""
    n, d = x.shape
    eye = np.eye(d, dtype=np.float64)
    cur = gmm

    for alpha in alpha_schedule:
        comp_lp = cur.component_logpdfs(x) + np.log(np.maximum(cur.weights, 1e-300))[None, :]
        log_q_cur = logsumexp(comp_lp, axis=1)
        # Responsibilities r_{ik} = q_k(x_i) / q(x_i)
        resp = np.exp(comp_lp - log_q_cur[:, None])

        # Alpha-divergence importance weights u_i^(alpha) proportional to p(x_i)^alpha * q(x_i)^(1-alpha) / q_buf(x_i)
        # At alpha = 1.0: forward KL p/q_buf (mass-covering)
        # At alpha = 0.5: Hellinger sqrt(p*q)/q_buf (variance-stabilized)
        # At alpha > 1.0: chi^2-interpolated (ESS-sharpening)
        log_u = alpha * log_p + (1.0 - alpha) * log_q_cur - log_q_buf
        log_u -= logsumexp(log_u)
        u = np.exp(log_u)

        # Effective weight per component
        rw = resp * u[:, None]  # (N, K)
        nk = np.sum(rw, axis=0)  # (K,)

        new_w = np.empty(cur.k, dtype=np.float64)
        new_m = np.empty((cur.k, d), dtype=np.float64)
        new_c = np.empty((cur.k, d, d), dtype=np.float64)

        for j in range(cur.k):
            if nk[j] < 1e-6:
                new_w[j] = min_weight
                new_m[j] = cur.means[j]
                new_c[j] = cur.covs[j]
                continue
            w_j = rw[:, j] / nk[j]
            mu_hat = w_j @ x
            diff = x - mu_hat[None, :]
            cov_emp = (diff * w_j[:, None]).T @ diff
            # Effective sample size for component j -> empirical Bayes shrinkage toward diagonal
            ess_j = 1.0 / max(float(np.sum(w_j * w_j)), 1e-12)
            shrink = min(0.5, (d + 2.0) / (ess_j + d + 2.0))
            cov_hat = (1.0 - shrink) * cov_emp + shrink * np.diag(np.diag(cov_emp)) + cov_reg * eye

            # Natural-gradient mirror-descent interpolation in moment/manifold parameters
            new_w[j] = max((1.0 - lr) * cur.weights[j] + lr * nk[j], min_weight)
            new_m[j] = (1.0 - lr) * cur.means[j] + lr * mu_hat
            new_c[j] = (1.0 - lr) * cur.covs[j] + lr * cov_hat

        new_w /= np.sum(new_w)
        cur = _GaussianMixtureManifold(new_w, new_m, new_c)

    return cur


def _eval_mis_log_q_buf(
    x_all: np.ndarray,
    proposals: list[tuple[int, object]],
) -> np.ndarray:
    """Compute exact Multiple Importance Sampling (balance heuristic) log proposal density."""
    n_tot = sum(cnt for cnt, _ in proposals)
    terms = []
    for cnt, prop in proposals:
        log_frac = np.log(cnt / n_tot)
        if isinstance(prop, tuple):
            scale, df = prop
            terms.append(log_frac + _student_t_logpdf_iso(x_all, scale, df))
        else:
            terms.append(log_frac + prop.logpdf(x_all))
    return logsumexp(np.vstack(terms), axis=0)


def fit_and_sample_alpha_flow(
    target,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Adaptive alpha(t)-Divergence Natural-Gradient GMM Flow (<= 2,000 evals) and sample."""
    rng = np.random.default_rng(seed)

    # Budget allocation: 5 rounds x 400 log_prob_batch evals = 2,000 calls exact (<= 2,000)
    # Round 0: broad mass-covering Student-t(0, 1.6^2 I, df=5)
    n_per_round = 400
    init_scale = 1.6
    init_df = 5.0

    x0 = _sample_student_t_iso(rng, n_per_round, dim, init_scale, init_df)
    lp0 = target.log_prob_batch(x0)

    x_buf = [x0]
    lp_buf = [lp0]
    proposals: list[tuple[int, object]] = [(n_per_round, (init_scale, init_df))]

    # Adaptive rounds t = 1..4: anneal alpha(t) from mass-covering to ESS-sharpening
    # Early rounds use alpha=0.6 -> 1.0 (forward KL mass-covering)
    # Later rounds anneal alpha=1.0 -> 1.25 (toward chi^2 ESS maximization)
    k_comp = 6
    round_schedules = [
        [0.6, 0.8, 1.0, 1.0, 1.0, 1.0],
        [0.8, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.1, 1.15, 1.15],
        [1.0, 1.0, 1.1, 1.15, 1.2, 1.2],
    ]

    x_all = x0
    lp_all = lp0
    log_q_buf = _eval_mis_log_q_buf(x_all, proposals)
    lw0 = lp_all - log_q_buf
    w0 = np.exp(lw0 - logsumexp(lw0))
    gmm = _init_gmm_from_weighted(x_all, w0, k_comp, rng)
    gmm = _alpha_natural_gradient_fit(
        x_all, lp_all, log_q_buf, gmm, alpha_schedule=round_schedules[0], lr=0.8, cov_reg=0.02
    )

    for r_idx in range(1, 5):
        # Sample from slightly tempered/broadened current GMM for exploration (85% current GMM + 15% broadened)
        # Keep exact proposal object in MIS replay buffer!
        prop_covs = gmm.covs * (1.20 if r_idx < 3 else 1.08)
        prop_gmm = _GaussianMixtureManifold(gmm.weights, gmm.means, prop_covs)
        x_new = prop_gmm.sample(rng, n_per_round)
        lp_new = target.log_prob_batch(x_new)

        x_buf.append(x_new)
        lp_buf.append(lp_new)
        proposals.append((n_per_round, prop_gmm))

        x_all = np.vstack(x_buf)
        lp_all = np.concatenate(lp_buf)
        log_q_buf = _eval_mis_log_q_buf(x_all, proposals)

        sched = round_schedules[min(r_idx, len(round_schedules) - 1)]
        gmm = _alpha_natural_gradient_fit(
            x_all, lp_all, log_q_buf, gmm, alpha_schedule=sched, lr=0.75, cov_reg=0.01
        )

    # Final polishing on full 2,000-point MIS replay buffer: compare K in {4, 6, 8} by held-out IS ESS
    n_tot = x_all.shape[0]
    perm = rng.permutation(n_tot)
    n_tr = int(0.8 * n_tot)
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    lw_tr = lp_all[tr_idx] - log_q_buf[tr_idx]
    w_tr = np.exp(lw_tr - logsumexp(lw_tr))

    best_gmm = gmm
    best_ess = -1.0

    # Candidate 0: current adapted GMM polished on train split
    candidates = [
        _alpha_natural_gradient_fit(
            x_all[tr_idx],
            lp_all[tr_idx],
            log_q_buf[tr_idx],
            gmm,
            alpha_schedule=[1.0, 1.0, 1.1, 1.15, 1.2],
            lr=0.7,
            cov_reg=0.008,
        )
    ]
    for k_try in (2, 3, 5, 8):
        for _ in range(2):
            c_init = _init_gmm_from_weighted(x_all[tr_idx], w_tr, k_try, rng, cov_floor=0.04)
            c_fit = _alpha_natural_gradient_fit(
                x_all[tr_idx],
                lp_all[tr_idx],
                log_q_buf[tr_idx],
                c_init,
                alpha_schedule=[0.8, 1.0, 1.0, 1.0, 1.0, 1.1, 1.15, 1.2],
                lr=0.8,
                cov_reg=0.008,
            )
            candidates.append(c_fit)

    # Select candidate maximizing validation IS ESS (evaluated via MIS importance weights)
    lw_buf_va = lp_all[va_idx] - log_q_buf[va_idx]
    w_p_va = np.exp(lw_buf_va - logsumexp(lw_buf_va))
    for cand in candidates:
        lq_va = cand.logpdf(x_all[va_idx])
        # Estimate E_p[p/q] = E_q_buf[(p/q_buf) * (p/q)] -> 1 / ESS_ratio
        # Equivalent stable proxy: ESS of importance weights on validation points
        log_ratio = lp_all[va_idx] - lq_va
        # E_p[exp(log_ratio)] / (E_p[1])^2 via self-normalized w_p_va:
        # Actually Z_hat = E_q_buf[p/q_buf], and chi^2+1 = E_p[p/q] / Z = sum w_p_va * exp(log_ratio - log_Z_va)
        log_z_va = float(logsumexp(lw_buf_va) - np.log(len(va_idx)))
        log_chi2_p1 = float(logsumexp(np.log(np.maximum(w_p_va, 1e-300)) + log_ratio - log_z_va))
        ess_proxy = float(np.exp(-log_chi2_p1))
        if ess_proxy > best_ess:
            best_ess = ess_proxy
            best_gmm = cand

    # Refit winning K on full 2,000-point buffer with final alpha(t) polish
    final_gmm = _alpha_natural_gradient_fit(
        x_all,
        lp_all,
        log_q_buf,
        best_gmm,
        alpha_schedule=[1.0, 1.0, 1.05, 1.1, 1.15],
        lr=0.7,
        cov_reg=0.006,
    )

    samples = final_gmm.sample(rng, n_samples)
    log_q = final_gmm.logpdf(samples)
    return samples, log_q
