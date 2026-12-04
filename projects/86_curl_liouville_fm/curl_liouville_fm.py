"""[MUTABLE] Curl-Gauge Liouville Flow Matching (baseline: 4-step affine Laplace flow)."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

N_ODE_STEPS = 4
N_OPT_STEPS = 40


def build_flow(
    counted_target: CountedTarget,
    dim: int,
    seed: int = 0,
) -> tuple[Callable[[int, int], np.ndarray], Callable[[np.ndarray], np.ndarray], int]:
    """Fit a 4-step curl-free diagonal affine flow to a Laplace approximation.

    Returns ``(sample_fn, log_q_fn, n_ode_steps)``.
    """
    # Find mode via damped gradient ascent (Adam)
    mu = jnp.zeros((dim,), dtype=jnp.float64)
    m = jnp.zeros((dim,), dtype=jnp.float64)
    v = jnp.zeros((dim,), dtype=jnp.float64)
    lr = 0.08
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    for t in range(1, N_OPT_STEPS + 1):
        _, g = counted_target.value_and_grad(mu)
        g = jnp.where(jnp.isfinite(g), jnp.clip(g, -50.0, 50.0), 0.0)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g**2)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        mu = mu + lr * m_hat / (jnp.sqrt(v_hat) + eps_adam)

    # Estimate diagonal scale via finite-difference curvature around mu
    delta = 1e-2
    _, g_plus = counted_target.value_and_grad(mu + delta)
    _, g_minus = counted_target.value_and_grad(mu - delta)
    diag_hess = -(g_plus - g_minus) / (2.0 * delta)
    diag_hess = jnp.where(jnp.isfinite(diag_hess) & (diag_hess > 1e-3), diag_hess, 0.25)
    sigma = jnp.clip(1.0 / jnp.sqrt(diag_hess), 0.2, 4.0)

    mu_np = np.asarray(mu, dtype=np.float64)
    sigma_np = np.asarray(sigma, dtype=np.float64)

    # 4-step Euler integration of constant-rate diagonal affine velocity:
    # x_{k+1} = s * x_k + d, where s = sigma^(1/4), d = mu / (1 + s + s^2 + s^3)
    s_np = sigma_np ** (1.0 / N_ODE_STEPS)
    denom = 1.0 + s_np + s_np**2 + s_np**3
    d_np = mu_np / denom
    log_det_jac = float(N_ODE_STEPS * np.sum(np.log(s_np)))

    def sample_fn(n_samples: int, samp_seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(samp_seed)
        x = rng.normal(0.0, 1.0, size=(n_samples, dim))
        for _ in range(N_ODE_STEPS):
            x = x * s_np[None, :] + d_np[None, :]
        return x

    def log_q_fn(x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float64)
        for _ in range(N_ODE_STEPS):
            z = (z - d_np[None, :]) / s_np[None, :]
        log_p0 = -0.5 * np.sum(z**2, axis=-1) - 0.5 * dim * np.log(2.0 * np.pi)
        return log_p0 - log_det_jac

    return sample_fn, log_q_fn, N_ODE_STEPS
