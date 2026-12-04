"""Baseline discrete MCMC sampler: Single-site Gibbs-with-Gradients (GWG).

Implements Grathwohl et al. (2021) single-site GWG on binary {0, 1}^D targets
with exact Metropolis-Hastings acceptance to guarantee exact discrete invariance.
"""

from __future__ import annotations

import numpy as np


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def run_discrete_mcmc(
    log_prob_fn,
    grad_log_prob_fn,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 1200,
    burn_in: int = 200,
) -> np.ndarray:
    """Run single-site GWG chains on a binary {0, 1}^D target.

    Returns:
        chains: Array of shape ``(n_chains, n_steps - burn_in, dim)`` in ``{0, 1}``.
    """
    rng = np.random.default_rng(seed)
    kept = n_steps - burn_in
    chains = np.zeros((n_chains, kept, dim), dtype=np.float64)

    for c in range(n_chains):
        x = rng.integers(0, 2, size=(dim,)).astype(np.float64)
        lp = float(log_prob_fn(x))
        grad = np.asarray(grad_log_prob_fn(x), dtype=np.float64)

        for t in range(n_steps):
            # GWG forward proposal: flip site i with log-prob ~ 0.5 * (1 - 2*x_i) * grad_i
            fwd_logits = 0.5 * (1.0 - 2.0 * x) * grad
            log_q_fwd = _log_softmax(fwd_logits)
            probs_fwd = np.exp(log_q_fwd)
            i = int(rng.choice(dim, p=probs_fwd))

            x_prop = x.copy()
            x_prop[i] = 1.0 - x_prop[i]
            lp_prop = float(log_prob_fn(x_prop))
            grad_prop = np.asarray(grad_log_prob_fn(x_prop), dtype=np.float64)

            rev_logits = 0.5 * (1.0 - 2.0 * x_prop) * grad_prop
            log_q_rev = _log_softmax(rev_logits)

            log_alpha = (lp_prop + log_q_rev[i]) - (lp + log_q_fwd[i])
            if np.log(rng.uniform()) < log_alpha:
                x = x_prop
                lp = lp_prop
                grad = grad_prop

            if t >= burn_in:
                chains[c, t - burn_in] = x

    return chains
