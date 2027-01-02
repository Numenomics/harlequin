"""Exact HMC samplers comparing Unwhitened, Cholesky-Whitened, Circulant-Whitened,
and Fourier-Accelerated (Lattice QCD k-space mass matrix) HMC on 1D/2D GP posteriors.

All samplers use:
- Strict evaluation counting (likelihood + gradient calls).
- Full wall-clock accounting (setup/factorization + warmup + sampling).
- Fixed step size & mass matrix after warmup so the sampling chain satisfies exact
  detailed balance (Tier T2 asymptotic exactness).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import scipy.linalg
import scipy.special

from shared.metrics import min_ess

from circulant_embedding import (
    CirculantEmbedding1D,
    CirculantEmbedding2D,
    KernelName,
    dense_covariance_1d,
    dense_covariance_2d,
)

LikelihoodType = Literal["poisson", "bernoulli"]
SamplerMethod = Literal[
    "unwhitened_diag_hmc",
    "cholesky_whitened_hmc",
    "circulant_whitened_hmc",
    "fourier_accel_hmc",
]


@dataclass
class GPLikelihood:
    """Factorized Poisson (LGCP) or Bernoulli likelihood on latent GP field f."""

    kind: LikelihoodType
    y: np.ndarray
    offset: float = 0.0  # e.g. log cell area for LGCP

    def log_lik_and_grad(self, f: np.ndarray) -> tuple[float, np.ndarray]:
        """Return (log p(y | f), grad_f log p(y | f))."""
        eta = f + self.offset
        if self.kind == "poisson":
            # Clip eta softly only against float64 overflow in exp (> 500)
            eta_safe = np.clip(eta, -50.0, 50.0)
            rate = np.exp(eta_safe)
            ll = float(np.sum(self.y * eta_safe - rate))
            grad = self.y - rate
            return ll, grad
        if self.kind == "bernoulli":
            # Stable log-sigmoid: y * eta - log(1 + exp(eta))
            ll = float(np.sum(self.y * eta - np.logaddexp(0.0, eta)))
            prob = scipy.special.expit(eta)
            grad = self.y - prob
            return ll, grad
        raise ValueError(f"Unknown likelihood kind '{self.kind}'.")

    def mean_neg_hessian_diag(self, f: np.ndarray) -> float:
        """Average curvature -d^2/df_i^2 log p(y | f) for Fourier k-space mass tuning."""
        eta = np.clip(f + self.offset, -50.0, 50.0)
        if self.kind == "poisson":
            return float(np.mean(np.exp(eta)))
        if self.kind == "bernoulli":
            p = scipy.special.expit(eta)
            return float(np.mean(p * (1.0 - p)))
        raise ValueError(f"Unknown likelihood kind '{self.kind}'.")


@dataclass
class HMCResult:
    """Strictly metered output of a multi-chain HMC run."""

    method: str
    dim: int
    embed_size: int
    draws: np.ndarray  # shape (n_chains, n_samples, dim) in f-space
    accept_rate: float
    step_size: float
    n_leapfrog: int
    grad_evals: int  # total gradient evals (warmup + sampling)
    sample_grad_evals: int  # gradient evals during sampling phase only
    setup_sec: float
    warmup_sec: float
    sample_sec: float
    total_sec: float
    min_ess: float
    median_ess: float
    max_rhat: float
    ess_per_sec: float  # min_ess / total_sec (honest: includes setup + warmup!)
    sample_ess_per_sec: float  # min_ess / sample_sec
    evals_per_ess: float  # sample_grad_evals / min_ess


def split_rhat_max(chains: np.ndarray) -> float:
    """Compute max split-Rhat across dimensions (Vehtari et al. 2021)."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    c, n, d = arr.shape
    half = n // 2
    if half < 4 or c < 1:
        return float("nan")
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)
    m = split.shape[0]
    chain_means = np.mean(split, axis=1)  # (M, D)
    chain_vars = np.var(split, axis=1, ddof=1)  # (M, D)
    w = np.mean(chain_vars, axis=0)
    b = half * np.var(chain_means, axis=0, ddof=1)
    var_plus = ((half - 1.0) / half) * w + b / half
    rhat = np.where(w > 1e-15, np.sqrt(var_plus / np.maximum(w, 1e-30)), 1.0)
    return float(np.max(rhat))


def _per_dim_ess_summary(chains: np.ndarray, max_dims_check: int = 256) -> tuple[float, float]:
    """Return (min_ess, median_ess). For very high D > max_dims_check, evaluate
    both strided coordinates and lowest/highest-variance & Fourier-projected modes
    to keep ESS computation fast while faithfully capturing worst-case mixing."""
    c, n, d = chains.shape
    if d <= max_dims_check:
        # Compute per-dim ESS using exact shared.metrics.min_ess on individual slices
        # plus direct call for min_ess consistency.
        m_ess = min_ess(chains)
        # Fast vectorized median ESS estimate on same split formula
        vals = _all_dim_ess(chains)
        return float(m_ess), float(np.median(vals))
    # For D > 256 (e.g. 1024, 4096, 16384): check a representative 128-coord stride
    # PLUS global mean & first 8 spatial Fourier projections (slowest modes!).
    idx = np.linspace(0, d - 1, 128, dtype=int)
    sub = chains[:, :, idx]
    # Add global mean and low-k modes (which suffer most from critical slowing down!)
    mean_mode = np.mean(chains, axis=2, keepdims=True)
    # Cosine probes at k=1,2,3,4
    t = np.linspace(0.0, 2.0 * np.pi, d, endpoint=False)
    probes = np.stack([np.cos(k * t) for k in (1, 2, 3, 4)] + [np.sin(k * t) for k in (1, 2, 3, 4)], axis=1)
    probes /= np.linalg.norm(probes, axis=0, keepdims=True)
    low_k = chains @ probes  # (C, N, 8)
    combined = np.concatenate([sub, mean_mode, low_k], axis=2)
    m_ess = min_ess(combined)
    vals = _all_dim_ess(combined)
    return float(m_ess), float(np.median(vals))


def _all_dim_ess(chains: np.ndarray) -> np.ndarray:
    """Per-dimension split-ESS matching shared.metrics.min_ess."""
    c, n, d = chains.shape
    half = n // 2
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    m = split.shape[0]
    n_fft = 1 << (2 * half - 1).bit_length()
    out = np.empty(d, dtype=np.float64)
    for j in range(d):
        s_j = split[:, :, j]
        cm = np.mean(s_j, axis=1)
        cv = np.var(s_j, axis=1, ddof=1)
        w = np.mean(cv)
        if w < 1e-15:
            out[j] = float(m * half)
            continue
        b = half * np.var(cm, ddof=1)
        var_plus = ((half - 1.0) / half) * w + b / half
        xc = s_j - cm[:, None]
        fft = np.fft.rfft(xc, n=n_fft, axis=1)
        acf = np.fft.irfft(fft * np.conj(fft), n=n_fft, axis=1)[:, :half]
        acf /= np.maximum(acf[:, :1], 1e-30)
        rho = 1.0 - (w - np.mean(cv[:, None] * acf, axis=0)) / var_plus
        rho[0] = 1.0
        tau = 1.0
        t = 1
        while t + 1 < half:
            ps = rho[t] + rho[t + 1]
            if ps <= 0.0:
                break
            tau += 2.0 * ps
            t += 2
        out[j] = (m * half) / max(1.0, tau)
    return out


# ---------------------------------------------------------------------------
# Generic Leapfrog HMC Core (Diagonal Mass in Chosen Parameterization)
# ---------------------------------------------------------------------------


def _run_hmc_chains(
    *,
    method: str,
    dim_f: int,
    param_dim: int,
    logp_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    to_f: Callable[[np.ndarray], np.ndarray],
    mass_diag: np.ndarray,
    adapt_mass_fn: Callable[[np.ndarray], np.ndarray] | None,
    n_chains: int,
    n_warmup: int,
    n_samples: int,
    n_leapfrog: int,
    init_step_size: float,
    target_accept: float,
    setup_sec: float,
    seed: int,
) -> HMCResult:
    """Run multi-chain HMC with dual-averaging step-size adaptation in warmup
    and strictly fixed kernel during sampling."""
    rng = np.random.default_rng(seed)

    # Counters
    grad_counter = [0]

    def counted_vag(q: np.ndarray) -> tuple[float, np.ndarray]:
        grad_counter[0] += 1
        return logp_and_grad(q)

    def leapfrog_step(
        q: np.ndarray,
        lp: float,
        grad: np.ndarray,
        eps: float,
        inv_m: np.ndarray,
        sqrt_m: np.ndarray,
        chain_rng: np.random.Generator,
        jitter: bool = False,
    ) -> tuple[np.ndarray, float, np.ndarray, float, bool]:
        # State-independent trajectory randomization (Neal 2011) eliminates harmonic
        # U-turn resonance at T ~ pi while strictly preserving detailed balance.
        if jitter:
            lo_l = max(1, n_leapfrog // 2)
            hi_l = n_leapfrog + (n_leapfrog - lo_l)
            n_steps = int(chain_rng.integers(lo_l, hi_l + 1))
            eps_use = float(eps * chain_rng.uniform(0.85, 1.15))
        else:
            n_steps = n_leapfrog
            eps_use = eps

        p0 = chain_rng.standard_normal(param_dim) * sqrt_m
        ke0 = 0.5 * float(np.sum((p0**2) * inv_m))
        h0 = -lp + ke0

        q_prop = q.copy()
        p = p0 + 0.5 * eps_use * grad
        diverged = False
        lp_prop = lp
        grad_prop = grad
        for step_idx in range(n_steps):
            q_prop = q_prop + eps_use * (inv_m * p)
            lp_prop, grad_prop = counted_vag(q_prop)
            if not np.isfinite(lp_prop) or not np.all(np.isfinite(grad_prop)):
                diverged = True
                break
            if step_idx < n_steps - 1:
                p = p + eps_use * grad_prop
            else:
                p = p + 0.5 * eps_use * grad_prop

        if diverged:
            return q, lp, grad, 0.0, False

        ke1 = 0.5 * float(np.sum((p**2) * inv_m))
        h1 = -lp_prop + ke1
        log_alpha = h0 - h1
        if not np.isfinite(log_alpha):
            return q, lp, grad, 0.0, False
        alpha = float(min(1.0, np.exp(min(0.0, log_alpha))))
        if np.log(chain_rng.uniform()) < log_alpha:
            return q_prop, lp_prop, grad_prop, alpha, True
        return q, lp, grad, alpha, False

    # Initialize chains slightly perturbed around 0
    chain_rngs = [np.random.default_rng(seed + 1000 * c + 17) for c in range(n_chains)]
    qs = [chain_rngs[c].normal(0.0, 0.1, size=param_dim) for c in range(n_chains)]
    lps = []
    grads = []
    for c in range(n_chains):
        lp_c, g_c = counted_vag(qs[c])
        lps.append(lp_c)
        grads.append(g_c)

    # Warmup phase (dual averaging on chain 0 + optional mass update at midpoint)
    t_warm0 = time.perf_counter()
    m_vec = np.asarray(mass_diag, dtype=np.float64).copy()
    inv_m = 1.0 / m_vec
    sqrt_m = np.sqrt(m_vec)

    eps = float(init_step_size)
    mu_da = np.log(10.0 * eps)
    log_eps_bar = np.log(eps)
    h_bar = 0.0
    gamma_da = 0.05
    t0_da = 10.0
    kappa_da = 0.75
    da_iter = 0

    mid_warm = max(10, n_warmup // 2)
    warm_f_buf = []

    for it in range(n_warmup):
        alphas = []
        for c in range(n_chains):
            qs[c], lps[c], grads[c], a_c, _ = leapfrog_step(
                qs[c], lps[c], grads[c], eps, inv_m, sqrt_m, chain_rngs[c]
            )
            alphas.append(a_c)
        if adapt_mass_fn is not None and mid_warm // 2 <= it < mid_warm:
            for c in range(n_chains):
                warm_f_buf.append(to_f(qs[c]))

        if adapt_mass_fn is not None and it == mid_warm and len(warm_f_buf) >= 4:
            m_vec = np.asarray(adapt_mass_fn(np.asarray(warm_f_buf)), dtype=np.float64)
            inv_m = 1.0 / m_vec
            sqrt_m = np.sqrt(m_vec)
            # Reset dual averaging cleanly after mass update
            mu_da = np.log(10.0 * eps)
            log_eps_bar = np.log(eps)
            h_bar = 0.0
            da_iter = 0

        da_iter += 1
        mean_alpha = float(np.mean(alphas))
        w_da = 1.0 / (da_iter + t0_da)
        h_bar = (1.0 - w_da) * h_bar + w_da * (target_accept - mean_alpha)
        log_eps = mu_da - (np.sqrt(da_iter) / gamma_da) * h_bar
        log_eps = float(np.clip(log_eps, np.log(1e-5), np.log(2.0)))
        eps = float(np.exp(log_eps))
        m_da = da_iter ** (-kappa_da)
        log_eps_bar = m_da * log_eps + (1.0 - m_da) * log_eps_bar

    eps_fixed = float(np.exp(log_eps_bar))
    warmup_sec = time.perf_counter() - t_warm0

    # Sampling phase (strictly fixed step size & mass matrix -> exact T2 invariance!)
    evals_before_sample = grad_counter[0]
    t_samp0 = time.perf_counter()
    draws = np.empty((n_chains, n_samples, dim_f), dtype=np.float64)
    n_acc = 0
    for it in range(n_samples):
        for c in range(n_chains):
            qs[c], lps[c], grads[c], _, acc = leapfrog_step(
                qs[c], lps[c], grads[c], eps_fixed, inv_m, sqrt_m, chain_rngs[c], jitter=True
            )
            n_acc += int(acc)
            draws[c, it] = to_f(qs[c])
    sample_sec = time.perf_counter() - t_samp0
    total_sec = setup_sec + warmup_sec + sample_sec

    sample_evals = grad_counter[0] - evals_before_sample
    m_ess, med_ess = _per_dim_ess_summary(draws)
    # Use same representative subset for Rhat when D > 512 so summary stays fast
    if dim_f > 512:
        idx = np.linspace(0, dim_f - 1, 256, dtype=int)
        max_rhat = split_rhat_max(draws[:, :, idx])
    else:
        max_rhat = split_rhat_max(draws)

    return HMCResult(
        method=method,
        dim=dim_f,
        embed_size=param_dim,
        draws=draws,
        accept_rate=float(n_acc) / float(n_chains * n_samples),
        step_size=eps_fixed,
        n_leapfrog=n_leapfrog,
        grad_evals=grad_counter[0],
        sample_grad_evals=sample_evals,
        setup_sec=setup_sec,
        warmup_sec=warmup_sec,
        sample_sec=sample_sec,
        total_sec=total_sec,
        min_ess=m_ess,
        median_ess=med_ess,
        max_rhat=max_rhat,
        ess_per_sec=m_ess / max(total_sec, 1e-12),
        sample_ess_per_sec=m_ess / max(sample_sec, 1e-12),
        evals_per_ess=sample_evals / max(m_ess, 1e-12),
    )


# ---------------------------------------------------------------------------
# Public Sampler Entry Points (1D and 2D GP Posteriors)
# ---------------------------------------------------------------------------


def run_gp_hmc_1d(
    coords: np.ndarray,
    likelihood: GPLikelihood,
    method: SamplerMethod,
    *,
    kernel: KernelName = "matern32",
    lengthscale: float = 1.0,
    variance: float = 1.0,
    nugget: float = 1e-4,
    periodic: bool = False,
    n_chains: int = 4,
    n_warmup: int = 150,
    n_samples: int = 400,
    n_leapfrog: int = 10,
    target_accept: float = 0.75,
    seed: int = 42,
) -> HMCResult:
    """Run one of the four HMC methods on a 1D stationary GP posterior."""
    d = len(coords)
    t_setup0 = time.perf_counter()

    if method == "unwhitened_diag_hmc":
        K = dense_covariance_1d(coords, kernel, lengthscale, variance, nugget)
        L = scipy.linalg.cholesky(K, lower=True)
        K_inv = scipy.linalg.cho_solve((L, True), np.eye(d))
        setup_sec = time.perf_counter() - t_setup0

        def logp_and_grad(f: np.ndarray) -> tuple[float, np.ndarray]:
            k_inv_f = K_inv @ f
            lp_prior = -0.5 * float(np.dot(f, k_inv_f))
            ll, g_lik = likelihood.log_lik_and_grad(f)
            return lp_prior + ll, -k_inv_f + g_lik

        # Diagonal mass adapted to inverse marginal variance during warmup
        def adapt_mass(f_buf: np.ndarray) -> np.ndarray:
            v = np.var(f_buf, axis=0)
            return 1.0 / np.clip(v, 1e-4, 1e4)

        return _run_hmc_chains(
            method=method,
            dim_f=d,
            param_dim=d,
            logp_and_grad=logp_and_grad,
            to_f=lambda f: f,
            mass_diag=np.ones(d, dtype=np.float64),
            adapt_mass_fn=adapt_mass,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_leapfrog=n_leapfrog,
            init_step_size=0.05,
            target_accept=target_accept,
            setup_sec=setup_sec,
            seed=seed,
        )

    if method == "cholesky_whitened_hmc":
        K = dense_covariance_1d(coords, kernel, lengthscale, variance, nugget)
        L = scipy.linalg.cholesky(K, lower=True)
        setup_sec = time.perf_counter() - t_setup0

        def logp_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            f = L @ z
            ll, g_lik = likelihood.log_lik_and_grad(f)
            lp_prior = -0.5 * float(np.dot(z, z))
            grad_z = -z + (L.T @ g_lik)
            return lp_prior + ll, grad_z

        return _run_hmc_chains(
            method=method,
            dim_f=d,
            param_dim=d,
            logp_and_grad=logp_and_grad,
            to_f=lambda z: L @ z,
            mass_diag=np.ones(d, dtype=np.float64),
            adapt_mass_fn=None,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_leapfrog=n_leapfrog,
            init_step_size=0.15,
            target_accept=target_accept,
            setup_sec=setup_sec,
            seed=seed,
        )

    if method in ("circulant_whitened_hmc", "fourier_accel_hmc"):
        emb = CirculantEmbedding1D.from_grid(
            coords,
            kernel=kernel,
            lengthscale=lengthscale,
            variance=variance,
            nugget=nugget,
            periodic=periodic,
        )
        setup_sec = time.perf_counter() - t_setup0

        def logp_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            f = emb.forward(w)
            ll, g_lik = likelihood.log_lik_and_grad(f)
            lp_prior = -0.5 * float(np.dot(w, w))
            grad_w = -w + emb.adjoint(g_lik)
            return lp_prior + ll, grad_w

        if method == "circulant_whitened_hmc":
            mass_init = np.ones(emb.embed_size, dtype=np.float64)
            adapt_fn = None
        else:
            # Lattice QCD Fourier acceleration: M_w(k) = 1 + (D/M) * h_bar * lambda(k)
            # Exact f-space equivalence M_f(k) = S(k)^{-1} + h_bar holds for periodic (M = D);
            # for padded non-periodic embeddings (M > D), this is a valid SPD Fourier preconditioner.
            frac = float(emb.dim) / float(emb.embed_size)
            h0 = likelihood.mean_neg_hessian_diag(np.zeros(d))
            mass_init = 1.0 + frac * h0 * emb.eigvals_packed

            def adapt_fn(f_buf: np.ndarray) -> np.ndarray:
                h_bar = float(np.mean([likelihood.mean_neg_hessian_diag(f_i) for f_i in f_buf]))
                return 1.0 + frac * h_bar * emb.eigvals_packed

        return _run_hmc_chains(
            method=method,
            dim_f=d,
            param_dim=emb.embed_size,
            logp_and_grad=logp_and_grad,
            to_f=emb.forward,
            mass_diag=mass_init,
            adapt_mass_fn=adapt_fn,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_leapfrog=n_leapfrog,
            init_step_size=0.20,
            target_accept=target_accept,
            setup_sec=setup_sec,
            seed=seed,
        )

    raise ValueError(f"Unknown sampler method '{method}'.")


def run_gp_hmc_2d(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    likelihood: GPLikelihood,
    method: SamplerMethod,
    *,
    kernel: KernelName = "matern32",
    lengthscale: float = 1.0,
    variance: float = 1.0,
    nugget: float = 1e-4,
    periodic: bool = False,
    n_chains: int = 4,
    n_warmup: int = 150,
    n_samples: int = 400,
    n_leapfrog: int = 10,
    target_accept: float = 0.75,
    seed: int = 42,
) -> HMCResult:
    """Run one of the four HMC methods on a 2D spatial GP / LGCP posterior."""
    d = len(x_coords) * len(y_coords)
    t_setup0 = time.perf_counter()

    if method == "unwhitened_diag_hmc":
        K = dense_covariance_2d(x_coords, y_coords, kernel, lengthscale, variance, nugget)
        L = scipy.linalg.cholesky(K, lower=True)
        K_inv = scipy.linalg.cho_solve((L, True), np.eye(d))
        setup_sec = time.perf_counter() - t_setup0

        def logp_and_grad(f: np.ndarray) -> tuple[float, np.ndarray]:
            k_inv_f = K_inv @ f
            lp_prior = -0.5 * float(np.dot(f, k_inv_f))
            ll, g_lik = likelihood.log_lik_and_grad(f)
            return lp_prior + ll, -k_inv_f + g_lik

        def adapt_mass(f_buf: np.ndarray) -> np.ndarray:
            v = np.var(f_buf, axis=0)
            return 1.0 / np.clip(v, 1e-4, 1e4)

        return _run_hmc_chains(
            method=method,
            dim_f=d,
            param_dim=d,
            logp_and_grad=logp_and_grad,
            to_f=lambda f: f,
            mass_diag=np.ones(d, dtype=np.float64),
            adapt_mass_fn=adapt_mass,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_leapfrog=n_leapfrog,
            init_step_size=0.05,
            target_accept=target_accept,
            setup_sec=setup_sec,
            seed=seed,
        )

    if method == "cholesky_whitened_hmc":
        K = dense_covariance_2d(x_coords, y_coords, kernel, lengthscale, variance, nugget)
        L = scipy.linalg.cholesky(K, lower=True)
        setup_sec = time.perf_counter() - t_setup0

        def logp_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            f = L @ z
            ll, g_lik = likelihood.log_lik_and_grad(f)
            lp_prior = -0.5 * float(np.dot(z, z))
            grad_z = -z + (L.T @ g_lik)
            return lp_prior + ll, grad_z

        return _run_hmc_chains(
            method=method,
            dim_f=d,
            param_dim=d,
            logp_and_grad=logp_and_grad,
            to_f=lambda z: L @ z,
            mass_diag=np.ones(d, dtype=np.float64),
            adapt_mass_fn=None,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_leapfrog=n_leapfrog,
            init_step_size=0.15,
            target_accept=target_accept,
            setup_sec=setup_sec,
            seed=seed,
        )

    if method in ("circulant_whitened_hmc", "fourier_accel_hmc"):
        emb = CirculantEmbedding2D.from_grid(
            x_coords,
            y_coords,
            kernel=kernel,
            lengthscale=lengthscale,
            variance=variance,
            nugget=nugget,
            periodic=periodic,
        )
        setup_sec = time.perf_counter() - t_setup0

        def logp_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            f = emb.forward(w)
            ll, g_lik = likelihood.log_lik_and_grad(f)
            lp_prior = -0.5 * float(np.dot(w, w))
            grad_w = -w + emb.adjoint(g_lik)
            return lp_prior + ll, grad_w

        if method == "circulant_whitened_hmc":
            mass_init = np.ones(emb.embed_size, dtype=np.float64)
            adapt_fn = None
        else:
            frac = float(emb.dim) / float(emb.embed_size)
            h0 = likelihood.mean_neg_hessian_diag(np.zeros(d))
            mass_init = 1.0 + frac * h0 * emb.eigvals_packed

            def adapt_fn(f_buf: np.ndarray) -> np.ndarray:
                h_bar = float(np.mean([likelihood.mean_neg_hessian_diag(f_i) for f_i in f_buf]))
                return 1.0 + frac * h_bar * emb.eigvals_packed

        return _run_hmc_chains(
            method=method,
            dim_f=d,
            param_dim=emb.embed_size,
            logp_and_grad=logp_and_grad,
            to_f=emb.forward,
            mass_diag=mass_init,
            adapt_mass_fn=adapt_fn,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_leapfrog=n_leapfrog,
            init_step_size=0.20,
            target_accept=target_accept,
            setup_sec=setup_sec,
            seed=seed,
        )

    raise ValueError(f"Unknown sampler method '{method}'.")
