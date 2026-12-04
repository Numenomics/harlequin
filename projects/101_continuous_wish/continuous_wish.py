"""[MUTABLE] Continuous WISH solver on [0, 1]^d (baseline: serial Nested Sampling)."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp


def solve_evidence_and_posterior(
    log_lik_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int = 0,
    max_evals: int = 20_000,
) -> tuple[float, np.ndarray]:
    """Estimate log Z and draw posterior samples on [0, 1]^d.

    Baseline: Uniform-prior serial Nested Sampling with hit-and-run / RW-MH
    constrained to L(theta) > L_star inside [0, 1]^d.
    """
    rng = np.random.default_rng(seed)
    n_live = 64
    n_mcmc = 12
    # Reserve budget for initial live points + MCMC replacements
    n_iter = min(500, max(50, (max_evals - n_live) // (n_mcmc + 1)))

    lp_jit = jax.jit(log_lik_fn)

    live_x = rng.uniform(0.0, 1.0, size=(n_live, dim))
    live_lp = np.array([float(lp_jit(jnp.asarray(x))) for x in live_x], dtype=np.float64)

    dead_x = np.empty((n_iter, dim), dtype=np.float64)
    dead_lp = np.empty(n_iter, dtype=np.float64)
    log_weights = np.empty(n_iter, dtype=np.float64)

    log_vol = 0.0
    step_scale = 0.25

    for it in range(n_iter):
        worst_idx = int(np.argmin(live_lp))
        l_star = float(live_lp[worst_idx])
        dead_x[it] = live_x[worst_idx]
        dead_lp[it] = l_star

        # Volume contraction: dX_i = exp(-i/N) - exp(-(i+1)/N)
        log_dx = log_vol + np.log1p(-np.exp(-1.0 / n_live))
        log_weights[it] = l_star + log_dx
        log_vol -= 1.0 / n_live

        # Pick a surviving live point to clone and evolve under L > L_star
        candidates = [j for j in range(n_live) if j != worst_idx]
        src_idx = int(rng.choice(candidates))
        x = live_x[src_idx].copy()
        lp = float(live_lp[src_idx])

        n_acc = 0
        for _ in range(n_mcmc):
            prop = x + step_scale * rng.normal(size=(dim,))
            if np.all((prop >= 0.0) & (prop <= 1.0)):
                lp_prop = float(lp_jit(jnp.asarray(prop)))
                if lp_prop > l_star:
                    x, lp = prop, lp_prop
                    n_acc += 1
        if n_acc < 2:
            step_scale = max(0.02, step_scale * 0.85)
        elif n_acc > n_mcmc // 2:
            step_scale = min(0.5, step_scale * 1.1)

        live_x[worst_idx] = x
        live_lp[worst_idx] = lp

    # Final live points contribution
    log_w_live = live_lp + log_vol - np.log(n_live)
    all_x = np.vstack([dead_x, live_x])
    all_log_w = np.concatenate([log_weights, log_w_live])

    log_z_hat = float(logsumexp(all_log_w))
    probs = np.exp(all_log_w - log_z_hat)
    probs /= np.sum(probs)

    n_draws = 1000
    idx = rng.choice(len(all_x), size=n_draws, replace=True, p=probs)
    draws = all_x[idx]
    return log_z_hat, draws
