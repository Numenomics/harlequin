"""SPH Euler Flow solver for Project 83 (T3, MCMC Stream).

Anisotropic matrix-preconditioned SPH Euler/Wasserstein gradient flow:
  dx/dt = H @ (∇ log p(x) - ∇ log ρ(x))
where ρ is an SPH density estimate with covariance-adapted (whitened) Gaussian
kernel H=cov(X). Integrated with underdamped (momentum) Euler and
variance-preserving bandwidth scaling.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _safe_cov(x: np.ndarray) -> np.ndarray:
    """Covariance with diagonal jitter for numerical stability."""
    n, d = x.shape
    xc = x - np.mean(x, axis=0)
    cov = (xc.T @ xc) / max(n - 1, 1)
    tr = float(np.trace(cov)) / max(d, 1)
    scale = max(tr, 1e-3)
    cov = 0.95 * cov + 0.05 * (scale * np.eye(d))
    cov.flat[:: d + 1] += 1e-4 * scale
    return (cov + cov.T) * 0.5


def run_sph_euler_flow(
    target: Any,
    dim: int,
    seed: int = 0,
    n_particles: int = 128,
    n_steps: int = 300,
    lr: float = 0.08,
) -> np.ndarray:
    """Run preconditioned SPH Euler particle flow.

    Hard gates: strictly 128 particles, <= 300 gradient steps.
    """
    if n_particles != 128:
        raise ValueError("Hard gate requires strictly 128 particles.")
    if n_steps > 300:
        raise ValueError("Hard gate requires <= 300 gradient steps.")

    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_particles, dim))

    # Underdamped momentum (damped Hamiltonian / Nesterov-like particle flow)
    v = np.zeros_like(x)
    mu_mom = 0.6
    cov_ema = np.eye(dim)
    ema_beta = 0.2
    eps = 1e-8

    # Adagrad accumulator for stable preconditioned steps
    hist_sq = np.zeros_like(x)

    for step in range(n_steps):
        _, grad_lp = target.value_and_grad_batch(x)

        # Anisotropic covariance-adapted metric H = cov(X) (whitened coordinates)
        mean = np.mean(x, axis=0)
        xc = x - mean
        cov = _safe_cov(x)
        cov_ema = (1.0 - ema_beta) * cov_ema + ema_beta * cov
        H = (cov_ema + cov_ema.T) * 0.5

        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            H = H + 1e-2 * np.eye(dim)
            L = np.linalg.cholesky(H)

        # Whitened coordinates z = H^{-1/2} (x - mean)
        z = np.linalg.solve(L, xc.T).T  # (N, D)

        # Pairwise squared distances in whitened space
        diff_z = z[:, None, :] - z[None, :, :]  # (N, N, D)
        sq_dist = np.sum(diff_z * diff_z, axis=-1)  # (N, N)

        # SPH smoothing length h^2: choose h^2 from the whitened median
        # pairwise squared distance using a fixed target neighbor count
        # (n_ngb = 8), keeping the bulk self-term k_ii = 1 moderate while
        # naturally damping repulsion for isolated heavy-tail particles.
        med = float(np.median(sq_dist))
        n_ngb = 8.0
        h2 = med / max(2.0 * np.log(n_particles / n_ngb), 1.0)
        h2 = float(np.clip(h2, 0.25, 12.0))

        # SPH density: rho_i = sum_j W_H(x_i - x_j), Gaussian kernel
        log_k = -sq_dist / (2.0 * h2)
        log_k = log_k - np.max(log_k, axis=1, keepdims=True)
        k = np.exp(log_k)  # (N, N)
        rho = np.sum(k, axis=1, keepdims=True) + eps  # (N, 1)

        # Momentum-conserving symmetric SPH isothermal pressure-gradient force:
        # F_i = -sum_j (1/rho_i + 1/rho_j) * grad_{x_i} W_H(x_i - x_j)
        # Matrix-preconditioned: H @ F_i = (1/h2) * sum_j (k_ij/rho_i + k_ij/rho_j) (x_i - x_j)
        diff_x = x[:, None, :] - x[None, :, :]  # (N, N, D)
        w = k / rho + k / rho.T  # (N, N)
        repulsion_pre = np.sum(w[:, :, None] * diff_x, axis=1) / h2  # (N, D)

        # Target score term, matrix-preconditioned: H @ ∇ log p(x_i)
        score_pre = grad_lp @ H  # (N, D)

        # Exact Gaussian KDE deconvolution factor for the symmetric SPH
        # pressure force: on N(0, Sigma) with bandwidth h2*Sigma, the two
        # terms sum to (1/(1+h2) + h2/(1+h2+h2^2)) * (x_i - mu).
        deconv_scale = 1.0 / (1.0 / (1.0 + h2) + h2 / (1.0 + h2 + h2 * h2))

        # Full preconditioned SPH Euler flow drift (KL Wasserstein gradient)
        drift = score_pre + deconv_scale * repulsion_pre

        # Adagrad-normalized underdamped Euler / momentum integration
        hist_sq = 0.9 * hist_sq + 0.1 * (drift * drift)
        step_scale = lr / (np.sqrt(hist_sq) + 1e-6)
        # Anneal slightly for settling
        tfrac = step / max(n_steps - 1, 1)
        step_scale = step_scale * (1.0 - 0.2 * tfrac)

        v = mu_mom * v + step_scale * drift
        x = x + v

    return x
