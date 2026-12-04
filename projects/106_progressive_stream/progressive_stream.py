"""[MUTABLE] Anytime progressive posterior streaming solver for 106_progressive_stream.

Baseline: Independent Student-t Laplace Importance Sampling runs at each checkpoint
without reusing evaluations from earlier checkpoints.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp, gammaln

from shared.gates import CountedTarget
from shared.metrics import is_ess, pareto_khat


def _log_mv_student_t(x: np.ndarray, loc: np.ndarray, scale: np.ndarray, df: float) -> np.ndarray:
    """Log density of diagonal multivariate Student-t distribution."""
    d = x.shape[1]
    z2 = np.sum(((x - loc[None, :]) / scale[None, :]) ** 2, axis=1)
    log_norm = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - np.sum(np.log(scale))
    )
    return log_norm - 0.5 * (df + d) * np.log1p(z2 / df)


def _fit_laplace_diag(
    counted_target: CountedTarget,
    dim: int,
    n_opt_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Quick diagonal Laplace approximation using Adam + Hutchinson curvature."""
    theta = np.zeros(dim, dtype=np.float64)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    lr = 0.12

    for step in range(1, n_opt_steps + 1):
        _, g_j = counted_target.value_and_grad(jnp.asarray(theta))
        g = np.clip(np.asarray(g_j, dtype=np.float64), -1e3, 1e3)
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * (g * g)
        m_hat = m / (1.0 - 0.9**step)
        v_hat = v / (1.0 - 0.99**step)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-4)

    diag_hess = np.zeros(dim, dtype=np.float64)
    eps_fd = 1e-2
    n_hutch = 3
    _, g0_j = counted_target.value_and_grad(jnp.asarray(theta))
    g0 = np.asarray(g0_j, dtype=np.float64)
    for _ in range(n_hutch):
        z = rng.choice([-1.0, 1.0], size=dim)
        _, gp_j = counted_target.value_and_grad(jnp.asarray(theta + eps_fd * z))
        hv = (np.asarray(gp_j, dtype=np.float64) - g0) / eps_fd
        diag_hess += z * hv / n_hutch

    prec = np.clip(-diag_hess, 0.05, 1e3)
    scale = 1.25 / np.sqrt(prec)
    return theta, scale


def run_progressive_stream(
    counted_target: CountedTarget,
    dim: int,
    checkpoints: tuple[int, ...] = (250, 1000, 3000, 8000),
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Emit calibrated posterior snapshots at each evaluation checkpoint.

    Baseline: independent Laplace Student-t IS per checkpoint (no sample reuse).
    """
    rng = np.random.default_rng(seed)
    df = 5.0
    snapshots: list[dict[str, Any]] = []

    for cp_idx, budget in enumerate(checkpoints):
        remaining = budget - counted_target.total_calls
        if remaining < 30:
            raise ValueError(f"Insufficient remaining budget ({remaining}) at checkpoint {budget}")

        n_opt = min(25 if cp_idx == 0 else 15, max(5, remaining // 8))
        loc, scale = _fit_laplace_diag(counted_target, dim, n_opt, rng)

        n_particles = max(20, budget - counted_target.total_calls)
        # Sample multivariate Student-t(df, loc, diag(scale^2))
        z = rng.standard_normal((n_particles, dim))
        chi2 = rng.chisquare(df, size=(n_particles, 1))
        particles = loc[None, :] + z * scale[None, :] / np.sqrt(chi2 / df)

        log_q = _log_mv_student_t(particles, loc, scale, df)
        log_p = np.array(
            [float(counted_target.log_prob(jnp.asarray(x))) for x in particles],
            dtype=np.float64,
        )
        log_w = log_p - log_q
        k_hat = float(pareto_khat(log_w)) if n_particles >= 20 else float("inf")
        ess = float(is_ess(log_w))

        snapshots.append(
            {
                "evals_used": int(counted_target.total_calls),
                "particles": particles,
                "log_weights": log_w,
                "k_hat": k_hat,
                "ess": ess,
            }
        )

    return snapshots
