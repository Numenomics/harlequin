"""Baseline solver for Project 69: Suwa-Todo Continuous (T2, MCMC Stream).

Baseline: Standard reversible Multiple-Try Metropolis (MTM) with K = 8
candidate proposals per step.
"""

from __future__ import annotations

import numpy as np


def sample_suwa_todo_cont(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 400,
    k_tries: int = 8,
    step_scale: float = 0.65,
) -> dict[str, np.ndarray | float]:
    """Run reversible Multiple-Try Metropolis (K=8) and return chains + reject_rate."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    chains = np.zeros((n_chains, n_steps, dim), dtype=np.float64)
    total_props = n_chains * n_steps
    rejects = 0

    for c in range(n_chains):
        x = rng.normal(0.0, 0.5, size=(dim,))
        lp_x = float(target.log_prob(x))
        for t in range(n_steps):
            # Draw K candidate proposals y_1..y_K ~ N(x, step_scale^2 I)
            y_cands = x[None, :] + step_scale * rng.normal(size=(k_tries, dim))
            lp_y = target.log_prob_batch(y_cands)
            max_y = float(np.max(lp_y))
            w_y = np.exp(lp_y - max_y)
            p_y = w_y / np.sum(w_y)
            j = int(rng.choice(k_tries, p=p_y))
            y_sel = y_cands[j]

            # Draw K-1 auxiliary reference points around y_sel, plus x
            aux = y_sel[None, :] + step_scale * rng.normal(size=(k_tries - 1, dim))
            lp_aux = target.log_prob_batch(aux)
            all_aux_lp = np.concatenate([lp_aux, np.array([lp_x], dtype=np.float64)])
            max_aux = float(np.max(all_aux_lp))

            # Log ratio of sum of weights (symmetric proposal q cancels)
            log_sum_y = max_y + float(np.log(np.sum(w_y)))
            log_sum_x = max_aux + float(np.log(np.sum(np.exp(all_aux_lp - max_aux))))
            log_alpha = log_sum_y - log_sum_x

            if np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha:
                x = y_sel
                lp_x = float(lp_y[j])
            else:
                rejects += 1
            chains[c, t] = x

    return {"chains": chains, "reject_rate": float(rejects / max(total_props, 1))}
