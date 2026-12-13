"""[MUTABLE] Heavy-Tailed Levy-Bridge SMC Sampler for 98_levy_bridge.

Builds an adapted multivariate Cauchy (nu_0 = 1.0) reference distribution p_0(x)
from a local MAP/Hessian + radial scale probe so p(x)/p_0(x) stays bounded in
polynomial tails for all nu >= 1.0, then anneals along a CESS-adaptive geometric
Levy bridge pi_beta(x) proportional to p_0(x)^(1-beta) p(x)^beta with exact
radial-scaling and heavy-tailed Student-t jump MH rejuvenation kernels.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2 as chi2_dist


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.uniform() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def _student_t_logpdf(
    x: np.ndarray,
    mu: np.ndarray,
    prec: np.ndarray,
    logdet_cov: float,
    nu: float,
) -> np.ndarray:
    dim = x.shape[1]
    d = x - mu[None, :]
    quad = np.sum((d @ prec) * d, axis=-1)
    log_c = (
        gammaln(0.5 * (nu + dim))
        - gammaln(0.5 * nu)
        - 0.5 * dim * np.log(nu * np.pi)
        - 0.5 * logdet_cov
    )
    return log_c - 0.5 * (nu + dim) * np.log1p(quad / nu)


def _sample_stratified_student_t(
    rng: np.random.Generator,
    n: int,
    mu: np.ndarray,
    chol: np.ndarray,
    nu: float,
) -> np.ndarray:
    """Draw n samples from multivariate Student-t(mu, chol @ chol^T, nu) with radial stratification."""
    dim = len(mu)
    z = rng.normal(0.0, 1.0, size=(n, dim)) @ chol.T
    # Randomized stratified quantiles for chi-square scale mixture (exact Uniform(0,1) marginals)
    u = (np.arange(n, dtype=np.float64) + rng.uniform(size=n)) / n
    rng.shuffle(u)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    c2 = chi2_dist.ppf(u, df=nu)[:, None]
    return mu[None, :] + z / np.sqrt(c2 / nu)


def _cess(log_w: np.ndarray, log_inc: np.ndarray) -> float:
    """Zhou et al. Conditional ESS: N * (sum w_i G_i)^2 / (sum w_i G_i^2)."""
    lw = log_w - logsumexp(log_w)
    a = logsumexp(lw + log_inc)
    b = logsumexp(lw + 2.0 * log_inc)
    return float(len(log_w) * np.exp(2.0 * a - b))


def _fit_levy_reference(
    target,
    dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit location, scale matrix, and heavy-tailed nu_0 <= 1.0 using only target oracle."""
    def neg_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, grad = target.value_and_grad_batch(x[None, :])
        return float(-lp[0]), -grad[0]

    res = minimize(
        neg_obj,
        np.zeros(dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 40},
    )
    mu0 = np.asarray(res.x, dtype=np.float64)

    # Central finite-difference negative Hessian at mode
    eps = 1e-4
    pts = np.repeat(mu0[None, :], 2 * dim, axis=0)
    for j in range(dim):
        pts[2 * j, j] += eps
        pts[2 * j + 1, j] -= eps
    _, grads = target.value_and_grad_batch(pts)
    hess = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        hess[:, j] = -(grads[2 * j] - grads[2 * j + 1]) / (2.0 * eps)
    hess = 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(hess)
    eigvals = np.clip(eigvals, 1e-3, 1e4)
    h_inv = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    h_inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T

    # Radial probe in H^{-1/2}-whitened directions to estimate scale factor c0 = (nu + d) / nu
    # At mode of Student-t(mu, Sigma, nu), H = ((nu + d) / nu) * Sigma^{-1}.
    # Along r * H^{-1/2} u with ||u||=1, quad_Sigma = r^2 * nu / (nu + d),
    # and lp(0) - lp(r) = 0.5 * (nu + d) * log(1 + r^2 / (nu + d)).
    n_dirs = 8
    dirs = rng.normal(size=(n_dirs, dim))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    radii = np.array([0.0, 2.0, 5.0, 12.0, 30.0], dtype=np.float64)
    probe_pts = []
    for r in radii:
        if r == 0.0:
            probe_pts.append(mu0[None, :])
        else:
            probe_pts.append(mu0[None, :] + r * (dirs @ h_inv_sqrt.T))
    probe_arr = np.vstack(probe_pts)
    lp_probe = target.log_prob_batch(probe_arr)
    lp_center = float(lp_probe[0])

    # Average log-drop at large radii r = 12 and r = 30 to estimate (nu + d)
    lp_r12 = float(np.mean(lp_probe[1 + 2 * n_dirs : 1 + 3 * n_dirs]))
    lp_r30 = float(np.mean(lp_probe[1 + 3 * n_dirs : 1 + 4 * n_dirs]))
    slope = max((lp_r12 - lp_r30) / np.log(30.0 / 12.0), dim + 0.5)
    nu_est = float(np.clip(slope - dim, 1.0, 10.0))

    # Scale matrix matching target's covariance scale: Sigma_est = ((nu_est + d) / nu_est) * H^{-1}
    scale_factor = (nu_est + dim) / nu_est
    # Use Cauchy reference (nu_0 = 1.0) so p(x)/p_0(x) is guaranteed bounded at infinity for all nu >= 1.0
    # Slightly match tail scale when nu_est > 1.0
    nu0 = 1.0
    cov0 = scale_factor * h_inv
    cov0 = 0.5 * (cov0 + cov0.T)
    chol0 = np.linalg.cholesky(cov0 + 1e-8 * np.eye(dim))
    prec0 = np.linalg.inv(cov0 + 1e-8 * np.eye(dim))
    _, logdet0 = np.linalg.slogdet(cov0 + 1e-8 * np.eye(dim))
    return mu0, chol0, prec0, float(logdet0), nu0


def run_levy_bridge(
    target,
    dim: int,
    n_particles: int = 256,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Run Heavy-Tailed Cauchy Levy-Bridge SMC with radial-scaling + heavy-tailed rejuvenation."""
    rng = np.random.default_rng(seed)

    # 1. Fit heavy-tailed Cauchy (nu_0 = 1.0) reference distribution p_0(x)
    mu0, chol0, prec0, logdet0, nu0 = _fit_levy_reference(target, dim, rng)

    # 2. Initialize particles from p_0(x) with radial stratification
    particles = _sample_stratified_student_t(rng, n_particles, mu0, chol0, nu0)
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z = 0.0

    lp_0 = _student_t_logpdf(particles, mu0, prec0, logdet0, nu0)
    lp_t = target.log_prob_batch(particles)

    beta = 0.0
    target_cess = 0.85 * n_particles
    resample_thresh = 0.70 * n_particles
    radial_sigma = 0.45
    jump_scale = 1.1 / np.sqrt(max(dim, 1))
    max_steps = 25

    for _ in range(max_steps):
        if beta >= 1.0 - 1e-12:
            break
        delta_lp = lp_t - lp_0

        # Choose next beta via CESS bisection
        rem = 1.0 - beta
        if _cess(log_w, rem * delta_lp) >= target_cess:
            db = rem
        else:
            lo, hi = 0.0, rem
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                if _cess(log_w, mid * delta_lp) >= target_cess:
                    lo = mid
                else:
                    hi = mid
            db = max(lo, min(rem, 0.04))

        beta = min(1.0, beta + db)
        inc = db * delta_lp
        log_w_new = log_w + inc
        log_z += float(logsumexp(log_w_new) - logsumexp(log_w))
        log_w = log_w_new - logsumexp(log_w_new)
        w = np.exp(log_w)

        ess = 1.0 / float(np.sum(w * w))
        if ess < resample_thresh:
            idx = _systematic_resample(w, rng)
            particles = particles[idx].copy()
            lp_0 = lp_0[idx].copy()
            lp_t = lp_t[idx].copy()
            log_w = np.zeros(n_particles, dtype=np.float64)

        # Rejuvenate at current beta with exact pi_beta-invariant kernels
        lp_cur = (1.0 - beta) * lp_0 + beta * lp_t

        # Kernel A: Multiplicative radial-scaling MH: x' = mu0 + exp(s) * (x - mu0)
        # Exact Jacobian is exp(d * s)
        acc_r_sum = 0.0
        for _ in range(2):
            s = rng.normal(0.0, radial_sigma, size=n_particles)
            prop = mu0[None, :] + np.exp(s)[:, None] * (particles - mu0[None, :])
            lp_0_p = _student_t_logpdf(prop, mu0, prec0, logdet0, nu0)
            lp_t_p = target.log_prob_batch(prop)
            lp_prop = (1.0 - beta) * lp_0_p + beta * lp_t_p
            log_acc = (lp_prop - lp_cur) + dim * s
            acc = np.log(rng.uniform(size=n_particles)) < np.minimum(0.0, log_acc)
            particles[acc] = prop[acc]
            lp_0[acc] = lp_0_p[acc]
            lp_t[acc] = lp_t_p[acc]
            lp_cur[acc] = lp_prop[acc]
            acc_r_sum += float(np.mean(acc))
        radial_sigma = float(np.clip(radial_sigma * np.exp(0.2 * (0.5 * acc_r_sum - 0.35)), 0.08, 1.5))

        # Kernel B: Preconditioned heavy-tailed Student-t (df=2.0) jump RWMH (symmetric)
        acc_j_sum = 0.0
        for _ in range(3):
            z = rng.normal(0.0, 1.0, size=(n_particles, dim)) @ chol0.T
            c2 = rng.chisquare(2.0, size=(n_particles, 1))
            jump = jump_scale * z / np.sqrt(c2 / 2.0)
            prop = particles + jump
            lp_0_p = _student_t_logpdf(prop, mu0, prec0, logdet0, nu0)
            lp_t_p = target.log_prob_batch(prop)
            lp_prop = (1.0 - beta) * lp_0_p + beta * lp_t_p
            log_acc = lp_prop - lp_cur
            acc = np.log(rng.uniform(size=n_particles)) < np.minimum(0.0, log_acc)
            particles[acc] = prop[acc]
            lp_0[acc] = lp_0_p[acc]
            lp_t[acc] = lp_t_p[acc]
            lp_cur[acc] = lp_prop[acc]
            acc_j_sum += float(np.mean(acc))
        jump_scale = float(np.clip(jump_scale * np.exp(0.2 * (acc_j_sum / 3.0 - 0.30)), 0.08, 2.5))

    return {
        "particles": particles,
        "log_weights": log_w,
        "log_Z": log_z,
    }
