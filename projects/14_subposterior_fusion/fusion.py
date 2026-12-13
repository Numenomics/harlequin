"""Non-Gaussian subposterior fusion via whitened Skew-Normal product IS.

Models each shard subposterior p_k(theta) in symmetrically whitened coordinates
z = S_k^{-1/2}(theta - mu_k) as a factorized Multivariate Skew-Normal density
(one exact 1D Azzalini Skew-Normal per whitened coordinate):

    log p_hat_k(theta) = sum_{j=1}^D [
        -0.5 * ((z_j - xi_{k,j}) / omega_{k,j})^2
        + log Phi(alpha_{k,j} * (z_j - xi_{k,j}) / omega_{k,j})
    ] + const

Using exact 1D method-of-moments inversion for each coordinate j, every factor
matches the shard's exact mean mu_k, exact covariance Sigma_k, and thresholded
whitened skewness vector gamma_k without the O(1/sqrt(D)) rank-1 bottleneck.
When shards are symmetric (gamma_k = 0), the product reduces identically to
Gaussian Consensus MC.

Because log Phi is strictly concave, the product log-density
    log p_prod(theta) = sum_{k=1}^K log p_hat_k(theta)
is strictly log-concave with a unique global mode theta_map and exact PD
negative Hessian H. Damped Newton locates (theta_map, H), and Sobol-stratified
Laplace importance sampling with systematic resampling emits n_out draws from
the non-Gaussian product posterior.
"""

from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr, ndtri
from scipy.stats import qmc

_B = float(np.sqrt(2.0 / np.pi))
_C_SKEW = float((4.0 - np.pi) / 2.0)
_N_IS_PROPOSALS = 6000
_NEWTON_STEPS = 12


def _fit_whitened_sn_shards(
    shards: np.ndarray,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
]:
    """Fit exact moment-matched whitened-coordinate Skew-Normal factors per shard."""
    k_shards, n_shard, dim = shards.shape
    skew_se = float(np.sqrt(6.0 / max(n_shard, 10)))
    skew_thresh = 1.5 * skew_se

    factors = []
    total_prec = np.zeros((dim, dim), dtype=np.float64)
    total_prec_mu = np.zeros(dim, dtype=np.float64)

    for k in range(k_shards):
        x = shards[k]
        mu_k = np.mean(x, axis=0)
        cov_k = np.cov(x, rowvar=False)
        if cov_k.ndim == 0:
            cov_k = np.array([[float(cov_k)]], dtype=np.float64)
        cov_k = 0.5 * (cov_k + cov_k.T)
        cov_k = cov_k + 1e-7 * (np.trace(cov_k) / dim + 1e-8) * np.eye(dim)

        eigvals, eigvecs = np.linalg.eigh(cov_k)
        eigvals = np.maximum(eigvals, 1e-10)
        inv_sqrt_k = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
        prec_k = inv_sqrt_k @ inv_sqrt_k
        total_prec += prec_k
        total_prec_mu += prec_k @ mu_k

        # Symmetrically whitened draws z = S_k^{-1/2}(x - mu_k) have mean 0, cov I
        z = (x - mu_k[None, :]) @ inv_sqrt_k
        raw_skew = np.mean(z**3, axis=0)
        gamma = np.sign(raw_skew) * np.maximum(np.abs(raw_skew) - skew_thresh, 0.0)
        gamma = np.clip(gamma, -0.90, 0.90)

        # Exact 1D Azzalini moment inversion per whitened coordinate
        t = (np.abs(gamma) / _C_SKEW) ** (2.0 / 3.0)
        b_delta = np.sign(gamma) * np.sqrt(t / (1.0 + t))
        delta = np.clip(b_delta / _B, -0.97, 0.97)
        omega = 1.0 / np.sqrt(np.maximum(1.0 - (_B * delta) ** 2, 1e-6))
        xi_w = -omega * _B * delta
        alpha = delta / np.sqrt(np.maximum(1.0 - delta**2, 1e-6))

        # Standardized affine map y = (z - xi_w) / omega = A_k @ (theta - mu_k) - xi_w / omega
        # where A_k = diag(1 / omega) @ inv_sqrt_k
        a_k = (1.0 / omega)[:, None] * inv_sqrt_k
        shift_k = xi_w / omega
        factors.append((mu_k, a_k, shift_k, alpha))

    cov_cons = np.linalg.inv(0.5 * (total_prec + total_prec.T))
    cov_cons = 0.5 * (cov_cons + cov_cons.T)
    mu_cons = cov_cons @ total_prec_mu
    return factors, mu_cons, cov_cons


def _log_phi_and_derivs(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (log Phi(u), d/du log Phi(u), -d^2/du^2 log Phi(u)) stably."""
    lp = log_ndtr(u)
    log_phi = -0.5 * u * u - 0.5 * np.log(2.0 * np.pi)
    lam = np.where(
        u > -30.0,
        np.exp(np.clip(log_phi - lp, -500.0, 500.0)),
        -u - 1.0 / np.minimum(u, -1.0),
    )
    neg_d2 = np.maximum(lam * (lam + u), 0.0)
    return lp, lam, neg_d2


def _log_prod_sn(theta: np.ndarray, factors: list) -> np.ndarray:
    """Evaluate sum_k log p_hat_k(theta) up to additive constant for theta (N, D)."""
    out = np.zeros(theta.shape[0], dtype=np.float64)
    for mu_k, a_k, shift_k, alpha_k in factors:
        y = (theta - mu_k[None, :]) @ a_k.T - shift_k[None, :]
        out += -0.5 * np.sum(y * y, axis=1) + np.sum(log_ndtr(y * alpha_k[None, :]), axis=1)
    return out


def _log_prod_grad_hess(theta: np.ndarray, factors: list) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact value, gradient, and PD negative Hessian of log p_prod at theta (D,)."""
    dim = theta.shape[0]
    val = 0.0
    grad = np.zeros(dim, dtype=np.float64)
    neg_hess = np.zeros((dim, dim), dtype=np.float64)

    for mu_k, a_k, shift_k, alpha_k in factors:
        y = a_k @ (theta - mu_k) - shift_k
        u = alpha_k * y
        lp, lam, neg_d2 = _log_phi_and_derivs(u)
        val += -0.5 * float(np.dot(y, y)) + float(np.sum(lp))
        g_y = -y + alpha_k * lam
        h_y = 1.0 + (alpha_k * alpha_k) * neg_d2
        grad += a_k.T @ g_y
        neg_hess += (a_k.T * h_y[None, :]) @ a_k

    neg_hess = 0.5 * (neg_hess + neg_hess.T)
    return val, grad, neg_hess


def _systematic_resample(weights: np.ndarray, n_out: int, rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / n_out)
    u = u0 + np.arange(n_out, dtype=np.float64) / n_out
    return np.searchsorted(cdf, u)


def fuse_subposteriors(shards: np.ndarray, n_out: int = 2000) -> np.ndarray:
    """Fuse K shard subposterior draw arrays into n_out full-posterior draws.

    Args:
        shards: Array of shape ``(K, N_s, D)`` containing draws from K shards.
        n_out: Number of fused draws to return (default ``2000``).

    Returns:
        Array of shape ``(n_out, D)`` approximating the full-data posterior.
    """
    arr = np.asarray(shards, dtype=np.float64)
    _, _, dim = arr.shape
    rng = np.random.default_rng(0)

    # 1. Fit exact moment-matched whitened Skew-Normal factors per shard
    factors, mu_cons, cov_cons = _fit_whitened_sn_shards(arr)

    # 2. Maximize strictly log-concave product density via damped Newton
    theta_map = mu_cons.copy()
    neg_hess = np.linalg.inv(cov_cons + 1e-10 * np.eye(dim))
    for _ in range(_NEWTON_STEPS):
        val, grad, nh = _log_prod_grad_hess(theta_map, factors)
        step = np.linalg.solve(nh + 1e-10 * np.eye(dim), grad)
        alpha = 1.0
        for _ in range(6):
            cand = theta_map + alpha * step
            cand_val = float(_log_prod_sn(cand[None, :], factors)[0])
            if np.isfinite(cand_val) and cand_val >= val - 1e-12:
                theta_map = cand
                neg_hess = nh
                break
            alpha *= 0.5
        if float(np.linalg.norm(alpha * step)) < 1e-8:
            break

    cov_prop = np.linalg.inv(neg_hess + 1e-10 * np.eye(dim))
    cov_prop = 0.5 * (cov_prop + cov_prop.T)
    cov_is = 1.15 * cov_prop + 1e-12 * np.eye(dim)
    chol_is = np.linalg.cholesky(cov_is)

    # 3. Sobol-stratified Laplace proposals
    n_prop = max(_N_IS_PROPOSALS, 3 * n_out)
    try:
        n_qmc = 1 << int(np.ceil(np.log2(n_prop)))
        engine = qmc.Sobol(d=dim, scramble=True, seed=0)
        u = engine.random(n_qmc)[:n_prop]
        z = ndtri(np.clip(u, 1e-12, 1.0 - 1e-12))
    except Exception:
        z = rng.standard_normal((n_prop, dim))
    props = theta_map[None, :] + z @ chol_is.T

    # 4. Exact self-normalized importance weights against the Skew-Normal product
    log_p = _log_prod_sn(props, factors)
    log_q = -0.5 * np.sum(z * z, axis=1)
    lw = log_p - log_q
    lw = np.where(np.isfinite(lw), lw, -1e30)
    lw = lw - np.max(lw)
    w = np.exp(lw)
    w_sum = float(np.sum(w))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        w = np.ones(n_prop, dtype=np.float64) / n_prop
    else:
        w = w / w_sum

    # 5. Low-variance systematic resampling from the exact non-Gaussian product
    idx = _systematic_resample(w, n_out, rng)
    return props[idx]
