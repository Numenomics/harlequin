"""Baseline Martingale Posteriors solver (Project 31).

Literature baseline: Standard predictive resampling rollout (Dirichlet-process /
Gaussian predictive updates) returning independent posterior draws theta(Y_{1:inf}).
"""

from __future__ import annotations

import numpy as np


def sample_martingale_posterior(
    kind: str,
    data,
    dim: int,
    n_draws: int = 256,
    n_future: int = 80,
    seed: int = 0,
) -> np.ndarray:
    """Vectorized predictive resampling rollout for martingale posterior draws."""
    rng = np.random.default_rng(seed)

    if kind == "gaussian_loc":
        y_obs = np.asarray(data, dtype=np.float64)
        n_obs = y_obs.shape[0]
        emp_mean = np.mean(y_obs, axis=0)
        emp_cov = np.cov(y_obs, rowvar=False, ddof=1) + 1e-4 * np.eye(dim)
        chol = np.linalg.cholesky(emp_cov)

        mean_curr = np.broadcast_to(emp_mean, (n_draws, dim)).copy()
        for m in range(1, n_future + 1):
            scale = np.sqrt(1.0 + 1.0 / (n_obs + m - 1))
            y_new = mean_curr + scale * (rng.normal(size=(n_draws, dim)) @ chol.T)
            mean_curr = mean_curr + (y_new - mean_curr) / (n_obs + m)

        rem_scale = np.sqrt(1.0 / (n_obs + n_future))
        return mean_curr + rem_scale * (rng.normal(size=(n_draws, dim)) @ chol.T)

    if kind == "linreg":
        X, y = data
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_obs = X.shape[0]
        beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta_hat
        sigma_hat = float(np.sqrt(np.sum(resid ** 2) / max(n_obs - dim - 2, 1)))
        xtx = X.T @ X + 1e-4 * np.eye(dim)
        xtx_inv = np.linalg.inv(xtx)
        x_cov = (X.T @ X) / n_obs + 1e-4 * np.eye(dim)
        x_chol = np.linalg.cholesky(x_cov)

        beta_curr = np.broadcast_to(beta_hat, (n_draws, dim)).copy()
        xtx_inv_curr = np.broadcast_to(xtx_inv, (n_draws, dim, dim)).copy()

        for _ in range(n_future):
            x_new = rng.normal(size=(n_draws, dim)) @ x_chol.T  # (B, D)
            v = np.einsum("bij,bj->bi", xtx_inv_curr, x_new)  # (B, D)
            quad = np.sum(x_new * v, axis=-1)  # (B,)
            pred_var = (sigma_hat ** 2) * (1.0 + quad)
            y_new = np.sum(x_new * beta_curr, axis=-1) + np.sqrt(pred_var) * rng.normal(size=n_draws)
            denom = 1.0 + quad
            xtx_inv_curr = xtx_inv_curr - np.einsum("bi,bj->bij", v, v) / denom[:, None, None]
            err = y_new - np.sum(x_new * beta_curr, axis=-1)
            gain = np.einsum("bij,bj->bi", xtx_inv_curr, x_new)
            beta_curr = beta_curr + gain * err[:, None]

        rem_chol = np.linalg.cholesky((sigma_hat ** 2) * xtx_inv_curr)
        return beta_curr + np.einsum("bij,bj->bi", rem_chol, rng.normal(size=(n_draws, dim)))

    raise ValueError(f"Unknown task kind: {kind}")
