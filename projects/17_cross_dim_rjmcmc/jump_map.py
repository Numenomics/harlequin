"""Baseline Cross-Dimensional RJMCMC: Naive prior-draw birth/death kernel.

Alternates within-model random-walk Metropolis updates on active coefficients
with symmetric-probability prior-draw birth/death trans-dimensional jumps
across nested models K in {1, 2, 3}.
"""

from __future__ import annotations

import numpy as np


def run_rjmcmc(
    log_joint_fn,
    prior_std: float,
    max_k: int = 3,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 4000,
    burn_in: int = 500,
    rw_scale: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Run RJMCMC across nested models k in {1, ..., max_k}.

    Args:
        log_joint_fn: Callable ``(k, beta_k) -> log p(D, beta_k, M_k)``.
        prior_std: Prior standard deviation ``sigma_b`` for birth draws.
        max_k: Maximum model dimension (default 3).

    Returns:
        k_chains: Integer array ``(n_chains, n_kept)`` of visited model indices.
        beta_chains: Float array ``(n_chains, n_kept, max_k)`` zero-padded for inactive dims.
    """
    rng = np.random.default_rng(seed)
    n_kept = n_steps - burn_in
    k_chains = np.zeros((n_chains, n_kept), dtype=np.int64)
    beta_chains = np.zeros((n_chains, n_kept, max_k), dtype=np.float64)

    for c in range(n_chains):
        k = int(rng.integers(1, max_k + 1))
        beta = rng.normal(0.0, prior_std, size=(max_k,))
        beta[k:] = 0.0
        lj = float(log_joint_fn(k, beta[:k]))

        for t in range(n_steps):
            # 1. Within-model RWM update on active coordinates
            beta_prop = beta[:k] + rw_scale * rng.normal(size=(k,))
            lj_prop = float(log_joint_fn(k, beta_prop))
            if np.log(rng.uniform()) < (lj_prop - lj):
                beta[:k] = beta_prop
                lj = lj_prop

            # 2. Trans-dimensional birth/death move (symmetric 0.5 / 0.5 proposal)
            direction = 1 if rng.uniform() < 0.5 else -1
            if direction == 1 and k < max_k:
                # Birth: draw new coordinate from prior N(0, prior_std^2)
                u = float(rng.normal(0.0, prior_std))
                log_q_u = -0.5 * (u / prior_std) ** 2 - np.log(prior_std * np.sqrt(2.0 * np.pi))
                cand = beta[: k + 1].copy()
                cand[k] = u
                lj_cand = float(log_joint_fn(k + 1, cand))
                log_alpha = (lj_cand - lj) - log_q_u
                if np.log(rng.uniform()) < log_alpha:
                    k += 1
                    beta[:k] = cand
                    lj = lj_cand
            elif direction == -1 and k > 1:
                # Death: drop last coordinate
                u = float(beta[k - 1])
                log_q_u = -0.5 * (u / prior_std) ** 2 - np.log(prior_std * np.sqrt(2.0 * np.pi))
                cand = beta[: k - 1].copy()
                lj_cand = float(log_joint_fn(k - 1, cand))
                log_alpha = (lj_cand - lj) + log_q_u
                if np.log(rng.uniform()) < log_alpha:
                    beta[k - 1] = 0.0
                    k -= 1
                    lj = lj_cand

            if t >= burn_in:
                k_chains[c, t - burn_in] = k
                beta_chains[c, t - burn_in, :k] = beta[:k]

    return k_chains, beta_chains
