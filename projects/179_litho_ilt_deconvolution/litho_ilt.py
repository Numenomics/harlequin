"""Inverse Lithography Technology (Litho-ILT) Adjoint / Richardson-Lucy Deconvolution Proposal.

Exactness tier: T2 (strictly IS/IMH-exact once photomask M* is frozen).

Wild DNA gene:
    In sub-wavelength optical lithography, a photomask M projected through a blurry optical
    Point-Spread Function (PSF) kernel K prints the aerial image I = K * M. Naive masks
    rounded by diffraction blur corners, smear narrow ridges, and inflate feature widths.
    Inverse Lithography Technology (ILT) solves the inverse deconvolution problem
        min_{M >= 0} D(pi || K * M)
    via multiplicative Richardson-Lucy updates and adjoint mask-geometry gradients,
    synthesizing a pre-distorted curvilinear photomask M* (with inward-contracted cores,
    corner serifs, and SRAF assist peaks) so that the blurred proposal
        q(x) = (1 - eps) * (K * M*)(x) + eps * q_0(x)
    prints razor-sharp onto the target posterior pi(x). Exact IS/IMH weights then yield
    strictly unbiased T2 inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy import linalg, ndimage, special


# ---------------------------------------------------------------------------
# Self-contained benchmark targets (2D Atlas + d=6 curved ridge)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkTarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], np.ndarray]
    log_z: float
    exact_sample: Callable[[int, np.random.Generator], np.ndarray]
    true_mean: np.ndarray
    true_var: np.ndarray


def make_banana_2d(b: float = 0.25, sigma_x: float = 1.8, sigma_y: float = 0.40) -> BenchmarkTarget:
    log_norm = -np.log(2.0 * np.pi * sigma_x * sigma_y)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        x1, x2 = x[:, 0], x[:, 1]
        y = x2 - b * (x1**2 - sigma_x**2)
        return log_norm - 0.5 * (x1 / sigma_x) ** 2 - 0.5 * (y / sigma_y) ** 2

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        x1 = rng.normal(0.0, sigma_x, size=n)
        x2 = b * (x1**2 - sigma_x**2) + rng.normal(0.0, sigma_y, size=n)
        return np.column_stack([x1, x2])

    return BenchmarkTarget(
        name="banana_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.zeros(2),
        true_var=np.array([sigma_x**2, 2.0 * (b**2) * (sigma_x**4) + sigma_y**2]),
    )


def make_four_modes_2d(sep: float = 2.2, sigma: float = 0.65) -> BenchmarkTarget:
    centers = np.array([[-sep, -sep], [-sep, sep], [sep, -sep], [sep, sep]], dtype=np.float64)
    log_w = np.log(0.25)
    log_norm = -np.log(2.0 * np.pi * sigma**2)
    inv_var = 1.0 / (sigma**2)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diff = x[:, None, :] - centers[None, :, :]
        comp = log_w + log_norm - 0.5 * inv_var * np.sum(diff**2, axis=-1)
        return special.logsumexp(comp, axis=-1)

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.integers(0, 4, size=n)
        return centers[idx] + rng.normal(0.0, sigma, size=(n, 2))

    return BenchmarkTarget(
        name="four_modes_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.zeros(2),
        true_var=np.full(2, sep**2 + sigma**2),
    )


def make_neals_funnel_2d(sigma_v: float = 1.5) -> BenchmarkTarget:
    log_2pi = np.log(2.0 * np.pi)
    log_sv = np.log(sigma_v)

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        v, u = x[:, 0], x[:, 1]
        lp_v = -0.5 * (v / sigma_v) ** 2 - log_sv - 0.5 * log_2pi
        lp_u = -0.5 * (u**2) * np.exp(-v) - 0.5 * v - 0.5 * log_2pi
        return lp_v + lp_u

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        v = rng.normal(0.0, sigma_v, size=n)
        u = np.exp(0.5 * v) * rng.normal(0.0, 1.0, size=n)
        return np.column_stack([v, u])

    return BenchmarkTarget(
        name="neals_funnel_2d",
        dim=2,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.zeros(2),
        true_var=np.array([sigma_v**2, np.exp(0.5 * sigma_v**2)]),
    )


def make_curved_ridge_6d(
    b: float = 0.20, sigma_x: float = 1.4, sigma_y: float = 0.55
) -> BenchmarkTarget:
    """6D factorized Rosenbrock/Banana curved ridge (3 coupled curved pairs) with log Z = 0."""
    dim = 6
    pairs = 3
    log_norm = pairs * (-np.log(2.0 * np.pi * sigma_x * sigma_y))

    def log_prob(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        xe = x[:, 0::2]
        xo = x[:, 1::2]
        resid = xo - b * (xe**2 - sigma_x**2)
        return log_norm - 0.5 * np.sum((xe / sigma_x) ** 2 + (resid / sigma_y) ** 2, axis=-1)

    def exact_sample(n: int, rng: np.random.Generator) -> np.ndarray:
        xe = rng.normal(0.0, sigma_x, size=(n, pairs))
        xo = b * (xe**2 - sigma_x**2) + rng.normal(0.0, sigma_y, size=(n, pairs))
        out = np.empty((n, dim), dtype=np.float64)
        out[:, 0::2] = xe
        out[:, 1::2] = xo
        return out

    true_var = np.empty(dim, dtype=np.float64)
    true_var[0::2] = sigma_x**2
    true_var[1::2] = 2.0 * (b**2) * (sigma_x**4) + sigma_y**2
    return BenchmarkTarget(
        name="curved_ridge_6d",
        dim=dim,
        log_prob=log_prob,
        log_z=0.0,
        exact_sample=exact_sample,
        true_mean=np.zeros(dim),
        true_var=true_var,
    )


# ---------------------------------------------------------------------------
# Forward Optical PSF Kernels K(x - y) & Defensive Student-t Cover q_0(x)
# ---------------------------------------------------------------------------


class ForwardPSFKernel:
    """Normalized optical PSF convolution kernel K(x - y) (Gaussian or Student-t)."""

    def __init__(
        self,
        cov: np.ndarray,
        kind: Literal["gaussian", "student_t"] = "gaussian",
        df: float = 5.0,
    ) -> None:
        self.cov = np.asarray(cov, dtype=np.float64)
        self.dim = self.cov.shape[0]
        self.kind = kind
        self.df = float(df)
        self.chol = linalg.cholesky(self.cov, lower=True)
        self.inv_cov = linalg.cho_solve((self.chol, True), np.eye(self.dim))
        self.logdet = 2.0 * float(np.sum(np.log(np.diag(self.chol))))
        if kind == "gaussian":
            self.log_norm = -0.5 * (self.dim * np.log(2.0 * np.pi) + self.logdet)
        elif kind == "student_t":
            self.log_norm = (
                float(special.gammaln(0.5 * (self.df + self.dim)))
                - float(special.gammaln(0.5 * self.df))
                - 0.5 * self.dim * np.log(self.df * np.pi)
                - 0.5 * self.logdet
            )
        else:
            raise ValueError(f"Unknown kernel kind: {kind}")

    def log_kernel_matrix(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute log K(x_n - y_m) for x (N, d) and y (M, d), returning (N, M)."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        y = np.atleast_2d(np.asarray(y, dtype=np.float64))
        # Whiten x and y by L^{-1} so Mahalanobis distance is Euclidean
        wx = linalg.solve_triangular(self.chol, x.T, lower=True).T  # (N, d)
        wy = linalg.solve_triangular(self.chol, y.T, lower=True).T  # (M, d)
        # ||wx_n - wy_m||^2 = ||wx_n||^2 + ||wy_m||^2 - 2 wx_n . wy_m
        dist2 = (
            np.sum(wx**2, axis=1, keepdims=True)
            + np.sum(wy**2, axis=1, keepdims=True).T
            - 2.0 * (wx @ wy.T)
        )
        dist2 = np.maximum(dist2, 0.0)
        if self.kind == "gaussian":
            return self.log_norm - 0.5 * dist2
        return self.log_norm - 0.5 * (self.df + self.dim) * np.log1p(dist2 / self.df)

    def sample_noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n i.i.d. blur displacements from K(delta)."""
        z = rng.standard_normal(size=(n, self.dim)) @ self.chol.T
        if self.kind == "gaussian":
            return z
        chi2 = rng.chisquare(self.df, size=(n, 1))
        return z / np.sqrt(chi2 / self.df)


class DefensiveStudentT:
    """Heavy-tailed defensive cover q_0(x) > 0 everywhere."""

    def __init__(self, mean: np.ndarray, cov: np.ndarray, df: float = 3.5) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.cov = np.asarray(cov, dtype=np.float64)
        self.df = float(df)
        self.dim = self.mean.shape[0]
        self._kernel = ForwardPSFKernel(self.cov, kind="student_t", df=self.df)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        return self._kernel.log_kernel_matrix(x, self.mean[None, :])[:, 0]

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.mean[None, :] + self._kernel.sample_noise(n, rng)


# ---------------------------------------------------------------------------
# Pre-Distorted Photomask Proposal q(x) = (1 - eps) (K * M*)(x) + eps q_0(x)
# ---------------------------------------------------------------------------


class LithoILTProposal:
    """Convolved photomask proposal q(x) = (1 - eps) * sum_m alpha_m K(x - y_m) + eps * q_0(x)."""

    def __init__(
        self,
        mask_sites: np.ndarray,
        mask_weights: np.ndarray,
        psf: ForwardPSFKernel,
        defensive: DefensiveStudentT,
        eps: float = 0.04,
    ) -> None:
        self.mask_sites = np.asarray(mask_sites, dtype=np.float64)
        w = np.asarray(mask_weights, dtype=np.float64)
        if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("mask_weights must be nonnegative with positive sum")
        self.mask_weights = w / np.sum(w)
        self.log_mask_weights = np.where(
            self.mask_weights > 0.0, np.log(np.maximum(self.mask_weights, 1e-300)), -np.inf
        )
        self.psf = psf
        self.defensive = defensive
        self.eps = float(eps)
        self.M, self.dim = self.mask_sites.shape

    def log_aerial_image(self, x: np.ndarray) -> np.ndarray:
        """Compute log (K * M*)(x) in chunks to keep memory bounded."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n = x.shape[0]
        out = np.empty(n, dtype=np.float64)
        chunk = 2048
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            lk = self.psf.log_kernel_matrix(x[start:stop], self.mask_sites)
            out[start:stop] = special.logsumexp(lk + self.log_mask_weights[None, :], axis=-1)
        return out

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        log_img = self.log_aerial_image(x)
        if self.eps == 0.0:
            return log_img
        return np.logaddexp(
            np.log(1.0 - self.eps) + log_img, np.log(self.eps) + self.defensive.log_prob(x)
        )

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        n_def = int(rng.binomial(n, self.eps)) if self.eps > 0.0 else 0
        n_img = n - n_def
        parts = []
        if n_img > 0:
            idx = rng.choice(self.M, size=n_img, p=self.mask_weights)
            parts.append(self.mask_sites[idx] + self.psf.sample_noise(n_img, rng))
        if n_def > 0:
            parts.append(self.defensive.sample(n_def, rng))
        draws = np.vstack(parts)
        rng.shuffle(draws)
        return draws


# ---------------------------------------------------------------------------
# Continuous ILT Solvers: Richardson-Lucy & Adjoint Mask Pre-Distortion
# ---------------------------------------------------------------------------


def fit_ilt_photomask(
    probe_x: np.ndarray,
    probe_weights: np.ndarray,
    init_sites: np.ndarray,
    psf: ForwardPSFKernel,
    defensive: DefensiveStudentT,
    eps: float = 0.04,
    n_iters: int = 35,
    update_sites: bool = True,
    step_damp: float = 0.85,
    min_weight: float = 1e-6,
) -> tuple[LithoILTProposal, dict[str, list[float]]]:
    """Solve inverse lithography deconvolution min_{alpha, Y} KL(pi || (1-eps)(K*M) + eps q_0).

    Alternates:
      1. Multiplicative Richardson-Lucy deconvolution update on photomask weights alpha_m
         (strictly preserves alpha >= 0 and sum(alpha) == 1).
      2. Exact adjoint mask-geometry pre-distortion update on mask sites y_m (contracts
         mask cores inward and shifts curvature anchors/serifs to invert PSF blur).
    """
    x = np.asarray(probe_x, dtype=np.float64)
    t = np.asarray(probe_weights, dtype=np.float64)
    t = t / np.sum(t)
    sites = np.asarray(init_sites, dtype=np.float64).copy()
    M, d = sites.shape
    alpha = np.full(M, 1.0 / M, dtype=np.float64)
    log_q0 = defensive.log_prob(x)
    log_1me = np.log(1.0 - eps)
    log_e = np.log(eps) if eps > 0.0 else -np.inf

    history: dict[str, list[float]] = {"nll": [], "active_frac": []}

    for _ in range(n_iters):
        log_K = psf.log_kernel_matrix(x, sites)  # (N, M)
        log_alpha = np.log(np.maximum(alpha, 1e-300))
        log_joint = log_K + log_alpha[None, :]  # (N, M)
        log_img = special.logsumexp(log_joint, axis=-1)  # (N,)
        if eps > 0.0:
            log_q = np.logaddexp(log_1me + log_img, log_e + log_q0)
            log_resp_img = log_1me + log_img - log_q
        else:
            log_q = log_img
            log_resp_img = np.zeros_like(log_img)

        nll = -float(np.dot(t, log_q))
        history["nll"].append(nll)
        history["active_frac"].append(float(np.mean(alpha > 1e-3 / M)))

        # Posterior responsibility matrix R_{nm} = P(site m | x_n, aerial image)
        # Note: R_{nm} * t_n * P(image | x_n)
        log_R = log_joint - log_img[:, None] + log_resp_img[:, None]
        R = np.exp(log_R)  # (N, M)
        weighted_R = t[:, None] * R  # (N, M)

        # 1) Multiplicative Richardson-Lucy deconvolution update on mask weights alpha
        # Sum over n gives new unnormalized weights; renormalize over aerial mass
        alpha_rl = np.sum(weighted_R, axis=0)
        total_img_mass = float(np.sum(alpha_rl))
        if total_img_mass > 1e-12:
            alpha_rl = alpha_rl / total_img_mass
            alpha = (1.0 - step_damp) * alpha + step_damp * alpha_rl
            alpha = np.maximum(alpha, min_weight / M)
            alpha /= np.sum(alpha)

        # 2) Adjoint mask-geometry pre-distortion update on mask sites y_m
        if update_sites:
            if psf.kind == "gaussian":
                # Exact adjoint fixed point: y_m^* = sum_n w_{nm} x_n / sum_n w_{nm}
                denom = np.sum(weighted_R, axis=0)  # (M,)
                active = denom > 1e-12
                if np.any(active):
                    target_y = (weighted_R[:, active].T @ x) / denom[active, None]
                    sites[active] = (1.0 - step_damp) * sites[active] + step_damp * target_y
            else:
                # Student-t PSF: IRLS / adjoint weighting by (df + d) / (df + dist^2)
                wx = linalg.solve_triangular(psf.chol, x.T, lower=True).T
                wy = linalg.solve_triangular(psf.chol, sites.T, lower=True).T
                dist2 = np.maximum(
                    np.sum(wx**2, axis=1, keepdims=True)
                    + np.sum(wy**2, axis=1, keepdims=True).T
                    - 2.0 * (wx @ wy.T),
                    0.0,
                )
                t_scale = (psf.df + d) / (psf.df + dist2)
                eff_w = weighted_R * t_scale
                denom = np.sum(eff_w, axis=0)
                active = denom > 1e-12
                if np.any(active):
                    target_y = (eff_w[:, active].T @ x) / denom[active, None]
                    sites[active] = (1.0 - step_damp) * sites[active] + step_damp * target_y

    proposal = LithoILTProposal(
        mask_sites=sites, mask_weights=alpha, psf=psf, defensive=defensive, eps=eps
    )
    return proposal, history


def build_naive_kde_and_ilt(
    target: BenchmarkTarget,
    psf: ForwardPSFKernel,
    n_mask_sites: int = 48,
    n_pilot_probes: int = 2500,
    eps: float = 0.04,
    n_iters: int = 35,
    rng: np.random.Generator | None = None,
) -> tuple[LithoILTProposal, LithoILTProposal, LithoILTProposal, dict[str, list[float]]]:
    """Build (1) Adjoint+RL ILT proposal, (2) RL-weights-only ILT, and (3) Naive KDE K * pi_hat.

    All three share the exact same blurry forward kernel K, defensive cover q_0, and
    **oracle pilot draws** from target.exact_sample (explicitly isolating deconvolution
    pre-distortion gain over naive KDE K * pi_hat given an identical pilot cloud, rather
    than cold-start pilot discovery cost).
    """
    rng = np.random.default_rng(0) if rng is None else rng

    # Pilot sample set representing what a cheap warmup gives for naive KDE
    pilot_x = target.exact_sample(n_pilot_probes, rng)
    mean0 = np.mean(pilot_x, axis=0)
    cov0 = 2.5 * np.cov(pilot_x.T) + 0.5 * np.eye(target.dim)
    defensive = DefensiveStudentT(mean=mean0, cov=cov0, df=3.5)

    # Subsample M initial mask sites from the pilot
    site_idx = rng.choice(n_pilot_probes, size=n_mask_sites, replace=False)
    init_sites = pilot_x[site_idx].copy()

    # Naive KDE proposal: uniform weights on pilot sites convolved with blurry PSF K
    naive_kde = LithoILTProposal(
        mask_sites=init_sites,
        mask_weights=np.full(n_mask_sites, 1.0 / n_mask_sites),
        psf=psf,
        defensive=defensive,
        eps=eps,
    )

    probe_w = np.full(n_pilot_probes, 1.0 / n_pilot_probes, dtype=np.float64)

    # RL-only deconvolution (fixed sites, reweighted mask including sparse SRAF pruning)
    ilt_rl_only, _ = fit_ilt_photomask(
        pilot_x,
        probe_w,
        init_sites,
        psf,
        defensive,
        eps=eps,
        n_iters=n_iters,
        update_sites=False,
    )

    # Full Adjoint + RL ILT (pre-distorted mask sites + RL weights)
    ilt_full, hist = fit_ilt_photomask(
        pilot_x,
        probe_w,
        init_sites,
        psf,
        defensive,
        eps=eps,
        n_iters=n_iters,
        update_sites=True,
    )
    return ilt_full, ilt_rl_only, naive_kde, hist


# ---------------------------------------------------------------------------
# 2D Grid Richardson-Lucy Optical Litho Deconvolution (Corner Serifs & SRAFs)
# ---------------------------------------------------------------------------


def grid_richardson_lucy_ilt(
    target_image: np.ndarray,
    psf_sigma_px: float,
    n_iters: int = 40,
    eps_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discrete 2D Richardson-Lucy ILT deconvolution showing literal corner serif & SRAF peaks.

    Given normalized target density image T >= 0 (sum(T) == 1) and Gaussian blur PSF K_sigma,
    solves min_{M >= 0, sum M = 1} KL(T || K_sigma * M) via
        M^{(t+1)} = M^{(t)} * (K_sigma * (T / (K_sigma * M^{(t)}))).

    Returns:
        mask: pre-distorted photomask M* (normalized to sum 1)
        printed_ilt: blurred aerial image K_sigma * M*
        printed_naive: naively blurred image K_sigma * T
    """
    T = np.asarray(target_image, dtype=np.float64)
    T = np.maximum(T, 0.0)
    T = T / np.sum(T)

    printed_naive = ndimage.gaussian_filter(T, sigma=psf_sigma_px, mode="constant", cval=0.0)
    printed_naive = printed_naive / np.sum(printed_naive)

    M = T.copy()
    for _ in range(n_iters):
        conv_M = ndimage.gaussian_filter(M, sigma=psf_sigma_px, mode="constant", cval=0.0)
        ratio = T / np.maximum(conv_M, eps_floor)
        adjoint = ndimage.gaussian_filter(ratio, sigma=psf_sigma_px, mode="constant", cval=0.0)
        M = M * adjoint
        M = np.maximum(M, 0.0)
        M /= np.sum(M)

    printed_ilt = ndimage.gaussian_filter(M, sigma=psf_sigma_px, mode="constant", cval=0.0)
    printed_ilt /= np.sum(printed_ilt)
    return M, printed_ilt, printed_naive


# ---------------------------------------------------------------------------
# Exact IS / IMH Evaluation & TV Distance Metrics
# ---------------------------------------------------------------------------


@dataclass
class EvalMetrics:
    ess_frac: float
    log_z_hat: float
    log_z_err: float
    tv_est: float
    mean: np.ndarray
    var: np.ndarray


def evaluate_proposal_is(
    proposal: LithoILTProposal,
    target: BenchmarkTarget,
    n_samples: int,
    rng: np.random.Generator,
) -> EvalMetrics:
    """Exact self-normalized IS evaluation: ESS, log Z error, and exact Monte Carlo TV estimate."""
    draws = proposal.sample(n_samples, rng)
    log_p = target.log_prob(draws)
    log_q = proposal.log_prob(draws)
    lw = log_p - log_q
    log_z_hat = float(special.logsumexp(lw) - np.log(n_samples))
    w = np.exp(lw - special.logsumexp(lw))
    ess = float(1.0 / np.sum(w**2))
    # TV(pi, q) = 0.5 * E_q[ |pi(x)/q(x) - 1| ] using normalized pi(x) = exp(log_p - log_z)
    ratio = np.exp(np.clip(lw - target.log_z, -500.0, 500.0))
    tv_est = float(0.5 * np.mean(np.abs(ratio - 1.0)))
    mean = np.sum(draws * w[:, None], axis=0)
    var = np.sum(((draws - mean[None, :]) ** 2) * w[:, None], axis=0)
    return EvalMetrics(
        ess_frac=ess / n_samples,
        log_z_hat=log_z_hat,
        log_z_err=abs(log_z_hat - target.log_z),
        tv_est=tv_est,
        mean=mean,
        var=var,
    )


def run_imh(
    proposal: LithoILTProposal,
    target: BenchmarkTarget,
    n_steps: int,
    rng: np.random.Generator,
    burnin: int = 200,
) -> tuple[np.ndarray, float]:
    """Exact Independence Metropolis-Hastings using frozen ILT proposal."""
    total = n_steps + burnin
    props = proposal.sample(total, rng)
    lw = target.log_prob(props) - proposal.log_prob(props)
    u = np.log(rng.uniform(size=total))
    chain = np.empty_like(props)
    cur_x = props[0]
    cur_lw = lw[0]
    chain[0] = cur_x
    acc = 0
    for i in range(1, total):
        if u[i] < lw[i] - cur_lw:
            cur_x = props[i]
            cur_lw = lw[i]
            if i >= burnin:
                acc += 1
        chain[i] = cur_x
    return chain[burnin:], float(acc / max(n_steps, 1))
