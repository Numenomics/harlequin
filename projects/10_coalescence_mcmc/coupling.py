"""Mutable solver for 10_coalescence_mcmc: Coupled MCMC & Unbiased Glynn-Rhee Estimators."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from shared.gates import MeteredTarget


def _mala_mean_and_lp(
    metered_target: MeteredTarget,
    x: np.ndarray,
    step_size: float,
) -> tuple[np.ndarray, float]:
    lp_j, g_j = metered_target.value_and_grad(jnp.asarray(x, dtype=jnp.float64))
    lp = float(lp_j)
    g = np.clip(np.asarray(g_j, dtype=np.float64), -100.0, 100.0)
    mu = x + 0.5 * (step_size**2) * g
    return mu, lp


def _gaussian_logpdf(x: np.ndarray, mean: np.ndarray, scale: float) -> float:
    return float(-0.5 * np.sum(((x - mean) / scale) ** 2))


def coupled_mala_estimator(
    metered_target: MeteredTarget,
    dim: int,
    seed: int = 0,
    step_size: float = 0.08,
    k: int = 5,
    m: int = 25,
    max_steps: int = 200,
) -> tuple[np.ndarray, int]:
    """Maximal reflection coupling for MALA with Glynn-Rhee unbiased estimator."""
    rng = np.random.default_rng(seed)

    # Initial states from N(0, 0.5^2 I)
    x = rng.normal(0.0, 0.5, size=(dim,))
    y = rng.normal(0.0, 0.5, size=(dim,))
    mu_x, lp_x = _mala_mean_and_lp(metered_target, x, step_size)

    # Advance X by lag L=1 before coupling
    x_prop = mu_x + step_size * rng.normal(size=(dim,))
    mu_xp, lp_xp = _mala_mean_and_lp(metered_target, x_prop, step_size)
    log_q_fwd = _gaussian_logpdf(x_prop, mu_x, step_size)
    log_q_bwd = _gaussian_logpdf(x, mu_xp, step_size)
    if np.log(rng.uniform()) < (lp_xp + log_q_bwd - lp_x - log_q_fwd):
        x, mu_x, lp_x = x_prop, mu_xp, lp_xp

    mu_y, lp_y = _mala_mean_and_lp(metered_target, y, step_size)

    xs = [x.copy()]
    ys = [y.copy()]
    tau = max_steps
    met = False

    for t in range(1, max_steps + 1):
        # Maximal reflection coupling of N(mu_x, h^2 I) and N(mu_y, h^2 I)
        z = (mu_x - mu_y) / step_size
        z_norm = float(np.linalg.norm(z))
        x_dot = rng.normal(size=(dim,))
        x_prop = mu_x + step_size * x_dot

        if z_norm < 1e-12:
            y_prop = x_prop.copy()
            coupled_prop = True
        else:
            log_ratio = -0.5 * float(np.sum((x_dot + z) ** 2)) + 0.5 * float(np.sum(x_dot**2))
            if np.log(rng.uniform()) < log_ratio:
                y_prop = x_prop.copy()
                coupled_prop = True
            else:
                e = z / z_norm
                y_dot = x_dot - 2.0 * float(np.dot(e, x_dot)) * e
                y_prop = mu_y + step_size * y_dot
                coupled_prop = False

        # Common random number MH acceptance
        u_log = float(np.log(rng.uniform()))

        mu_xp, lp_xp = _mala_mean_and_lp(metered_target, x_prop, step_size)
        lq_fwd_x = _gaussian_logpdf(x_prop, mu_x, step_size)
        lq_bwd_x = _gaussian_logpdf(x, mu_xp, step_size)
        acc_x = u_log < (lp_xp + lq_bwd_x - lp_x - lq_fwd_x)
        if acc_x:
            x, mu_x, lp_x = x_prop, mu_xp, lp_xp

        if coupled_prop and acc_x and np.allclose(x_prop, y_prop, atol=1e-12):
            # If proposals coupled, check Y acceptance too
            lq_fwd_y = _gaussian_logpdf(y_prop, mu_y, step_size)
            lq_bwd_y = _gaussian_logpdf(y, mu_xp, step_size)
            acc_y = u_log < (lp_xp + lq_bwd_y - lp_y - lq_fwd_y)
            if acc_y:
                y, mu_y, lp_y = x.copy(), mu_x.copy(), lp_x
                if not met:
                    tau = t
                    met = True
        else:
            mu_yp, lp_yp = _mala_mean_and_lp(metered_target, y_prop, step_size)
            lq_fwd_y = _gaussian_logpdf(y_prop, mu_y, step_size)
            lq_bwd_y = _gaussian_logpdf(y, mu_yp, step_size)
            acc_y = u_log < (lp_yp + lq_bwd_y - lp_y - lq_fwd_y)
            if acc_y:
                y, mu_y, lp_y = y_prop, mu_yp, lp_yp

        xs.append(x.copy())
        ys.append(y.copy())

        if not met and np.allclose(x, y, atol=1e-12):
            tau = t
            met = True

        if met and t >= m:
            break

    # Glynn-Rhee unbiased estimator of E[X]
    # xs[t] corresponds to X_{t+1}, ys[t] corresponds to Y_t
    m_eff = min(m, len(xs) - 1)
    k_eff = min(k, m_eff)
    mcmc_avg = np.mean(xs[k_eff : m_eff + 1], axis=0)
    bc = np.zeros(dim, dtype=np.float64)
    for t in range(k_eff + 1, min(tau, len(xs))):
        weight = min(1.0, (t - k_eff) / max(m_eff - k_eff + 1, 1))
        bc += weight * (xs[t] - ys[t - 1])

    est_mean = mcmc_avg + bc
    return est_mean, int(tau)
