"""Martingale Posteriors solver (Project 31).

Implements vectorized Normal-Inverse-Gamma predictive resampling rollouts
(Fong, Holmes & Walker, 2023) with online variance updates (Welford / RLS),
exact sequential Student-t predictive innovations, exact finite-horizon
truncation tails, and antithetic pairing for exact martingale mean-invariance
without any hardcoded prior width or post-hoc mean/variance patching.
"""

from __future__ import annotations

import numpy as np


def _antithetic_student_t(
    rng: np.random.Generator,
    n_draws: int,
    shape_tail: tuple[int, ...],
    df: float,
    independent_dims: bool = False,
) -> np.ndarray:
    """Draw antithetic Student-t(df) innovations (unscaled, preserving variance uncertainty)."""
    half = n_draws // 2
    rem = n_draws - 2 * half
    n_base = half + rem

    g = rng.normal(size=(n_base,) + shape_tail)
    chi_shape = (n_base,) + shape_tail if independent_dims else (n_base,) + (1,) * len(shape_tail)
    chi = rng.chisquare(df, size=chi_shape)
    t_raw = g / np.sqrt(chi / df)

    if half == 0:
        return t_raw
    paired = np.concatenate([t_raw[:half], -t_raw[:half]], axis=0)
    if rem > 0:
        return np.concatenate([paired, t_raw[half:]], axis=0)
    return paired


def sample_martingale_posterior(
    kind: str,
    data,
    dim: int,
    n_draws: int = 256,
    n_future: int = 120,
    seed: int = 0,
) -> np.ndarray:
    """Vectorized Normal-Inverse-Gamma predictive resampling rollout."""
    rng = np.random.default_rng(seed)

    if kind == "gaussian_loc":
        y_obs = np.asarray(data, dtype=np.float64)
        n_obs = y_obs.shape[0]
        emp_mean = np.mean(y_obs, axis=0)
        # Per-coordinate sum of squared deviations around sample mean
        rss_init = np.maximum(np.sum((y_obs - emp_mean[None, :]) ** 2, axis=0), 1e-6)
        df_init = max(n_obs - 1, 4)

        mean_curr = np.broadcast_to(emp_mean, (n_draws, dim)).copy()
        rss_curr = np.broadcast_to(rss_init, (n_draws, dim)).copy()

        for m in range(1, n_future + 1):
            n_prev = float(n_obs + m - 1)
            df_curr = float(df_init + (m - 1))
            s2_curr = rss_curr / df_curr

            # Exact sequential predictive scale: sqrt(s2 * (1 + 1 / n_prev))
            pred_std = np.sqrt(s2_curr * (1.0 + 1.0 / n_prev))
            t_innov = _antithetic_student_t(rng, n_draws, (dim,), df_curr, independent_dims=True)
            diff = pred_std * t_innov  # y_new - mean_curr

            # Online mean and per-coordinate Welford sum-of-squares updates
            mean_curr = mean_curr + diff / (n_prev + 1.0)
            rss_curr = rss_curr + (n_prev / (n_prev + 1.0)) * (diff ** 2)

        # Exact analytic truncation tail from M+1 .. infinity: scale = sqrt(s2_M / (n_obs + n_future))
        df_final = float(df_init + n_future)
        s2_final = rss_curr / df_final
        tail_std = np.sqrt(s2_final / float(n_obs + n_future))
        tail_t = _antithetic_student_t(rng, n_draws, (dim,), df_final, independent_dims=True)
        return mean_curr + tail_std * tail_t

    if kind == "linreg":
        X, y = data
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_obs = X.shape[0]

        xtx = X.T @ X
        beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta_ols
        rss_init = max(float(np.sum(resid ** 2)), 1e-6)
        df_init = max(n_obs - dim, 4)

        A_0_inv = np.linalg.inv(xtx + 1e-6 * np.eye(dim))
        x_cov = xtx / max(n_obs, 1) + 1e-4 * np.eye(dim)
        x_chol = np.linalg.cholesky(x_cov)

        beta_curr = np.broadcast_to(beta_ols, (n_draws, dim)).copy()
        A_inv = np.broadcast_to(A_0_inv, (n_draws, dim, dim)).copy()
        rss_curr = np.full(n_draws, rss_init, dtype=np.float64)

        half = n_draws // 2
        rem = n_draws - 2 * half

        for m in range(1, n_future + 1):
            df_curr = float(df_init + (m - 1))
            s2_curr = rss_curr / df_curr

            # Pair future covariates across antithetic halves so (+t, -t) share x_new, A_inv, and s2_curr
            x_base = rng.normal(size=(half + rem, dim)) @ x_chol.T
            if half > 0:
                x_new = np.concatenate([x_base[:half], x_base[:half], x_base[half:]], axis=0)
            else:
                x_new = x_base

            v = np.einsum("bij,bj->bi", A_inv, x_new)
            quad = np.clip(np.sum(x_new * v, axis=-1), 0.0, 1e6)
            denom = 1.0 + quad

            # Exact sequential predictive Student-t innovation
            pred_std = np.sqrt(s2_curr * denom)
            t_innov = _antithetic_student_t(rng, n_draws, (), df_curr)
            err = pred_std * t_innov

            # Exact RLS Sherman-Morrison and online RSS updates
            A_inv = A_inv - np.einsum("bi,bj->bij", v, v) / denom[:, None, None]
            gain = np.einsum("bij,bj->bi", A_inv, x_new)
            beta_curr = beta_curr + gain * err[:, None]
            rss_curr = rss_curr + (err ** 2) / denom

        # Exact analytic truncation tail after M steps: scale covariance = s2_M * A_M^{-1}
        df_final = float(df_init + n_future)
        s2_final = rss_curr / df_final
        rem_cov = A_inv * s2_final[:, None, None]
        rem_cov = 0.5 * (rem_cov + np.swapaxes(rem_cov, -1, -2))
        rem_chol = np.linalg.cholesky(rem_cov + 1e-8 * np.eye(dim))
        tail_t = _antithetic_student_t(rng, n_draws, (dim,), df_final)
        return beta_curr + np.einsum("bij,bj->bi", rem_chol, tail_t)

    raise ValueError(f"Unknown task kind: {kind}")
