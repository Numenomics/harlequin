"""[MUTABLE] Active Subspace Importance Sampling for 91_active_subspace.

Paradigm (Constantine-style active subspaces for inverse problems):

1.  Identify the low-rank active subspace U in R^{d x r} as the dominant
    eigenvectors of the likelihood-gradient outer-product matrix
        C = E_prior[ g_lik(x) g_lik(x)^T ],   g_lik = grad_x log p(y | x),
    estimated on prior draws. The prior of this benchmark family is the
    standard Gaussian N(0, I_d) (program.md), so g_lik = g_post + x is
    recoverable from the metered posterior gradient. The effective rank r is
    detected automatically from the eigenvalue spectrum (relative threshold
    against the leading eigenvalue, capped) -- no target metadata is read.

2.  Fit the active-subspace density q_active on u = U^T x:
    MAP (L-BFGS + Newton polish) and a finite-difference precision in subspace
    coordinates give an exact full-covariance Laplace Gaussian (EXACT for the
    linear-Gaussian targets). PMC-style candidates (moment-matched Gaussian,
    weighted-EM Gaussian mixtures) are then fitted on importance draws from the
    Laplace proposal, and the winner is picked by OUT-OF-SAMPLE ESS on fresh
    draws from each candidate (no in-sample overfitting).

3.  Build the tractable full-space proposal
        q(x) = q_active(U^T x) * N(U_perp^T x; 0, I_{d-r}),
    where U_perp completes U to an orthonormal basis. Both factors are
    exactly normalized densities and the map x -> (U^T x, U_perp^T x) is
    orthogonal, hence log_q is 100% exact and normalized over all d
    dimensions: zero truncation bias from the orthogonal complement and
    unbiased IS / log_Z estimates.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

_LOG_2PI = np.log(2.0 * np.pi)

# --- fit hyperparameters (target-agnostic; no target metadata is consulted) ---
N_GRAD_DRAWS = 128      # prior draws for C = E[g_lik g_lik^T]
RANK_REL_TOL = 1e-7     # effective-rank threshold relative to leading eigenvalue
RANK_MAX = 12           # cap on detected rank
FD_EPS = 1e-5           # finite-difference step for the subspace Hessian
HESS_REL_FLOOR = 1e-9   # precision eigenvalue floor, relative to max eigenvalue
HESS_ABS_FLOOR = 1e-8   # absolute precision eigenvalue floor
N_STAGE_A = 8000        # stage-A refinement draws (PMC)
N_VALIDATE = 3000       # fresh draws per candidate for honest ESS validation
GMM_KS = (2, 4)         # EM mixture sizes tried against the simple candidates
GMM_ITERS = 60
GMM_TOL = 1e-8          # EM early-stop threshold on weighted log-lik gain
GMM_RESTARTS = 2
ACCEPT_RATIO = 1.01     # candidate must beat incumbent ESS by this factor ...
ACCEPT_DELTA = 0.003    # ... or by this absolute margin (parsimonious acceptance)


# ---------------------------------------------------------------------------
# Density objects on the r-D active subspace
# ---------------------------------------------------------------------------

class _Gaussian:
    """Full-covariance Gaussian on R^r (Cholesky for sampling, precision for eval)."""

    def __init__(self, mean: np.ndarray, chol: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.chol = np.asarray(chol, dtype=np.float64)
        self.r = self.mean.shape[0]
        self.log_det = 2.0 * float(np.sum(np.log(np.diag(self.chol))))
        inv_chol = np.linalg.inv(self.chol)
        self.prec = inv_chol.T @ inv_chol

    def logpdf(self, z: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(z, dtype=np.float64)) - self.mean
        maha = np.einsum("ni,ij,nj->n", d, self.prec, d, optimize=True)
        return -0.5 * (self.r * _LOG_2PI + self.log_det + maha)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        e = rng.standard_normal((n, self.r))
        return self.mean[None, :] + e @ self.chol.T


class _GaussianMixture:
    """Full-covariance Gaussian mixture on R^r."""

    def __init__(
        self,
        weights: np.ndarray,
        means: np.ndarray,
        chols: np.ndarray,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.weights = self.weights / np.sum(self.weights)
        self.means = np.asarray(means, dtype=np.float64)
        self.chols = np.asarray(chols, dtype=np.float64)
        self.r = self.means.shape[1]
        self.log_det = 2.0 * np.sum(
            np.log(np.diagonal(self.chols, axis1=1, axis2=2)), axis=1
        )
        inv_chol = np.linalg.inv(self.chols)  # (K, r, r), batched
        self.precs = inv_chol.transpose(0, 2, 1) @ inv_chol

    def logpdf(self, z: np.ndarray) -> np.ndarray:
        z2 = np.atleast_2d(np.asarray(z, dtype=np.float64))
        d = z2[:, None, :] - self.means[None, :, :]  # (n, K, r)
        maha = np.einsum("nki,kij,nkj->nk", d, self.precs, d, optimize=True)
        comps = (
            np.log(self.weights)[None, :]
            - 0.5 * (self.r * _LOG_2PI + self.log_det + maha)
        )
        return logsumexp(comps, axis=1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        counts = rng.multinomial(n, self.weights)
        parts = []
        for k, c in enumerate(counts):
            if c > 0:
                e = rng.standard_normal((int(c), self.r))
                parts.append(self.means[k][None, :] + e @ self.chols[k].T)
        return np.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# 1) Active subspace identification
# ---------------------------------------------------------------------------

def _detect_active_subspace(
    target,
    dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Eigendecomposition of C = E_prior[g_lik g_lik^T] with auto-ranked spectrum."""
    x0 = rng.standard_normal((N_GRAD_DRAWS, dim))
    _, grad = target.value_and_grad_batch(x0)
    # Prior is N(0, I_d) (program spec), so the likelihood gradient is g_post + x.
    g_lik = grad + x0
    c_mat = (g_lik.T @ g_lik) / g_lik.shape[0]
    c_mat = 0.5 * (c_mat + c_mat.T)

    eigvals, eigvecs = np.linalg.eigh(c_mat)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1]

    lead = float(eigvals[0])
    if not np.isfinite(lead) or lead <= 0.0:
        return np.eye(dim)[:, :1].copy(), 1
    r_eff = int(np.sum(eigvals > lead * RANK_REL_TOL))
    r_eff = int(np.clip(r_eff, 1, min(RANK_MAX, dim)))
    u_mat = np.ascontiguousarray(eigvecs[:, :r_eff])
    u_mat, _ = np.linalg.qr(u_mat)  # exact orthonormality for the product density
    return u_mat, r_eff


# ---------------------------------------------------------------------------
# 2) Laplace fit (MAP + finite-difference Hessian) in subspace coordinates
# ---------------------------------------------------------------------------

def _grad_z(target, u_mat: np.ndarray, z_pts: np.ndarray) -> np.ndarray:
    _, grad = target.value_and_grad_batch(z_pts @ u_mat.T)
    return grad @ u_mat


def _fd_precision(target, u_mat: np.ndarray, z_map: np.ndarray) -> np.ndarray:
    """Precision P = -nabla^2 log p in subspace coords via central differences.

    The Jacobian of grad log p is the (negative definite) Hessian of the log
    posterior; the precision is its negative.
    """
    r_dim = z_map.shape[0]
    eye = np.eye(r_dim) * FD_EPS
    g_plus = _grad_z(target, u_mat, z_map[None, :] + eye)
    g_minus = _grad_z(target, u_mat, z_map[None, :] - eye)
    jac = (g_plus - g_minus).T / (2.0 * FD_EPS)
    p_mat = -0.5 * (jac + jac.T)
    return p_mat


def _floor_precision(p_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eigvals, eigvecs = np.linalg.eigh(0.5 * (p_mat + p_mat.T))
    lam_max = max(float(np.max(eigvals)), 1.0)
    floor = max(HESS_ABS_FLOOR, lam_max * HESS_REL_FLOOR)
    eigvals = np.maximum(eigvals, floor)
    return eigvals, eigvecs


def _cov_chol(eigvals: np.ndarray, eigvecs: np.ndarray) -> np.ndarray:
    cov = (eigvecs / eigvals[None, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    jitter = 0.0
    for _ in range(6):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(cov.shape[0]))
        except np.linalg.LinAlgError:
            jitter = max(jitter * 10.0, 1e-12 * float(np.max(np.diag(cov))))
    return np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-12)))


def _subspace_laplace(target, u_mat: np.ndarray) -> _Gaussian:
    """MAP (L-BFGS + Newton polish) and exact curvature -> subspace Gaussian."""
    r_dim = u_mat.shape[1]

    def neg_obj(z_vec: np.ndarray) -> tuple[float, np.ndarray]:
        x_pt = z_vec[None, :] @ u_mat.T
        lp_val, grad = target.value_and_grad_batch(x_pt)
        return -float(lp_val[0]), -(grad[0] @ u_mat)

    z_map = np.zeros(r_dim, dtype=np.float64)
    try:
        res = minimize(
            neg_obj,
            z_map,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 80, "maxfun": 200, "ftol": 1e-14, "gtol": 1e-12},
        )
        if np.all(np.isfinite(res.x)):
            z_map = np.asarray(res.x, dtype=np.float64)
    except Exception:
        z_map = np.zeros(r_dim, dtype=np.float64)

    p_mat = _fd_precision(target, u_mat, z_map)
    eigvals, eigvecs = _floor_precision(p_mat)

    # One Newton polish step; keep it only if the log posterior improves.
    grad_z = _grad_z(target, u_mat, z_map[None, :])[0]
    z_new = z_map + np.linalg.solve((eigvecs * eigvals) @ eigvecs.T, grad_z)
    if np.all(np.isfinite(z_new)):
        lp_old = float(target.log_prob_batch((z_map[None, :] @ u_mat.T))[0])
        lp_new = float(target.log_prob_batch((z_new[None, :] @ u_mat.T))[0])
        if np.isfinite(lp_new) and lp_new >= lp_old:
            z_map = z_new
            p_mat = _fd_precision(target, u_mat, z_map)
            eigvals, eigvecs = _floor_precision(p_mat)

    return _Gaussian(z_map, _cov_chol(eigvals, eigvecs))


# ---------------------------------------------------------------------------
# 3) PMC refinement: candidate densities + honest out-of-sample ESS selection
# ---------------------------------------------------------------------------

def _fit_gmm(
    z: np.ndarray,
    wts: np.ndarray,
    k_comp: int,
    rng: np.random.Generator,
) -> _GaussianMixture:
    """Weighted EM for a full-covariance K-component mixture; best-of-restarts."""
    n_pts, r_dim = z.shape
    wts = wts / np.sum(wts)

    mu_g = wts @ z
    dz = z - mu_g
    cov_g = (dz * wts[:, None]).T @ dz
    cov_g = 0.5 * (cov_g + cov_g.T)
    reg = max(1e-10, 1e-6 * float(np.trace(cov_g)) / r_dim)

    best: tuple[float, _GaussianMixture] | None = None
    for _ in range(GMM_RESTARTS):
        idx = rng.choice(n_pts, size=k_comp, replace=False, p=wts)
        means = z[idx].copy()
        covs = np.stack([cov_g.copy() for _ in range(k_comp)])
        pks = np.full(k_comp, 1.0 / k_comp)
        ll_best = -np.inf
        prev_ll = -np.inf
        params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        for it in range(GMM_ITERS):
            sign_ld, logdet = np.linalg.slogdet(covs)
            if np.any(sign_ld <= 0) or not np.all(np.isfinite(logdet)):
                break
            precs = np.linalg.inv(covs)
            d = z[:, None, :] - means[None, :, :]  # (n, K, r)
            maha = np.einsum("nki,kij,nkj->nk", d, precs, d, optimize=True)
            comps = np.log(pks + 1e-300)[None, :] - 0.5 * (
                r_dim * _LOG_2PI + logdet + maha
            )
            log_norm = logsumexp(comps, axis=1)
            ll = float(wts @ log_norm)
            if np.isfinite(ll) and ll > ll_best:
                ll_best = ll
                params = (pks.copy(), means.copy(), covs.copy())
            if it > 0 and prev_ll > -np.inf and ll - prev_ll < GMM_TOL:
                break
            prev_ll = ll
            resp = np.exp(comps - log_norm[:, None])
            wr = wts[:, None] * resp
            nk = wr.sum(axis=0) + 1e-12
            means_new = (wr.T @ z) / nk[:, None]
            pks = nk / nk.sum()
            covs_new = np.empty_like(covs)
            for k in range(k_comp):
                dk = z - means_new[k]
                ck = (dk * wr[:, None, k]).T @ dk / nk[k]
                covs_new[k] = 0.5 * (ck + ck.T) + reg * np.eye(r_dim)
            means, covs = means_new, covs_new

        if params is not None and (best is None or ll_best > best[0]):
            try:
                chols = np.linalg.cholesky(params[2])
                best = (ll_best, _GaussianMixture(params[0], params[1], chols))
            except np.linalg.LinAlgError:
                continue

    if best is None:
        raise RuntimeError("GMM fit failed")
    return best[1]


def _ess_of_logw(log_w: np.ndarray) -> float:
    lw = log_w - logsumexp(log_w)
    w_vec = np.exp(lw)
    return float(1.0 / np.sum(w_vec**2))


def _refine_active_density(
    target,
    u_mat: np.ndarray,
    laplace: _Gaussian,
    rng: np.random.Generator,
):
    """Fit candidate active densities on stage-A IS draws; pick by honest ESS.

    Each candidate (Laplace, moment-matched Gaussian, weighted-EM mixtures) is
    scored OUT OF SAMPLE: fresh draws from the candidate itself are re-weighted
    against the target, so the selection cannot overfit the fitting population.
    """
    z_a = laplace.sample(N_STAGE_A, rng)
    lp_a = target.log_prob_batch(z_a @ u_mat.T)
    logw_a = lp_a - laplace.logpdf(z_a)
    w_a = np.exp(logw_a - logsumexp(logw_a))
    r_dim = u_mat.shape[1]

    candidates: list[tuple[str, object]] = [("laplace", laplace)]

    # Moment-matched Gaussian: weighted sample mean/covariance of stage A.
    try:
        mu = w_a @ z_a
        d_c = z_a - mu
        cov_mm = (d_c * w_a[:, None]).T @ d_c
        cov_mm = 0.5 * (cov_mm + cov_mm.T) + 1e-10 * np.eye(r_dim)
        candidates.append(("moment", _Gaussian(mu, np.linalg.cholesky(cov_mm))))
    except np.linalg.LinAlgError:
        pass

    # Weighted-EM mixtures.
    for k_comp in GMM_KS:
        try:
            candidates.append((f"gmm{int(k_comp)}", _fit_gmm(z_a, w_a, k_comp, rng)))
        except Exception:
            continue

    # Out-of-sample selection on fresh draws from each candidate.
    best_name, best_density, best_ess = "laplace", laplace, None
    for name, density in candidates:
        try:
            z_v = density.sample(N_VALIDATE, rng)
            lp_v = target.log_prob_batch(z_v @ u_mat.T)
            ess_v = _ess_of_logw(lp_v - density.logpdf(z_v))
        except Exception:
            continue
        if best_ess is None:
            best_name, best_density, best_ess = name, density, ess_v
            continue
        if np.isfinite(ess_v) and (
            ess_v > best_ess * ACCEPT_RATIO or ess_v - best_ess > ACCEPT_DELTA
        ):
            best_name, best_density, best_ess = name, density, ess_v
    return best_density


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def fit_and_sample_active_subspace(
    target,
    dim: int,
    n_samples: int = 2000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Active Subspace IS: exact normalized full-space proposal + IS draws."""
    rng = np.random.default_rng(seed)

    # 1) Low-rank active subspace from the likelihood-gradient outer product.
    u_mat, r_eff = _detect_active_subspace(target, dim, rng)

    # 2) Active-subspace density: Laplace, refined by ESS-validated candidates.
    laplace = _subspace_laplace(target, u_mat)
    density = _refine_active_density(target, u_mat, laplace, rng)

    # 3) Exact full-space proposal q(x) = q_active(U^T x) * N(U_perp^T x; 0, I).
    z_s = density.sample(n_samples, rng)
    w_perp = rng.standard_normal((n_samples, dim))
    u_perp = w_perp - (w_perp @ u_mat) @ u_mat.T  # exact N(0, I_{d-r}) on complement
    samples = z_s @ u_mat.T + u_perp
    log_q = density.logpdf(z_s) - 0.5 * np.sum(u_perp**2, axis=1) - 0.5 * (dim - r_eff) * _LOG_2PI
    return samples, log_q
