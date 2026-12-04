"""Discrete MCMC sampler: locally-balanced multi-flip GWG.

Improves on single-site GWG with informed Hamming-ball proposals that flip
1-3 bits per step. Proposal sites are sampled sequentially without replacement
using GWG locally-balanced logits; MH uses the exact unordered-set proposal
probability (sum over permutations) to preserve invariance.
"""

from __future__ import annotations

import numpy as np
from itertools import permutations


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def _log_prob_ordered(logits: np.ndarray, order: tuple[int, ...]) -> float:
    """Log prob of an ordered sequence under softmax sampling without replacement."""
    mask = np.ones(logits.shape[0], dtype=bool)
    lp = 0.0
    for idx in order:
        avail = np.where(mask)[0]
        avail_logits = logits[avail]
        m = np.max(avail_logits)
        shifted = avail_logits - m
        logz = m + np.log(np.sum(np.exp(shifted)))
        lp += float(logits[idx] - logz)
        mask[idx] = False
    return lp


def _log_prob_unordered_set(logits: np.ndarray, indices: tuple[int, ...]) -> float:
    """Log prob of selecting an unordered set via sequential W/O replacement."""
    k = len(indices)
    if k == 1:
        i = indices[0]
        m = np.max(logits)
        shifted = logits - m
        return float(logits[i] - (m + np.log(np.sum(np.exp(shifted)))))
    # enumerate permutations (k <= 4 so tiny)
    lps = []
    for perm in permutations(indices):
        lps.append(_log_prob_ordered(logits, perm))
    a = max(lps)
    return float(a + np.log(sum(np.exp(lp - a) for lp in lps)))


def _sample_without_replacement(rng: np.random.Generator, logits: np.ndarray, k: int) -> tuple[int, ...]:
    """Sample k distinct indices sequentially using softmax(logits) over remaining."""
    mask = np.ones(logits.shape[0], dtype=bool)
    chosen: list[int] = []
    for _ in range(k):
        avail = np.where(mask)[0]
        avail_logits = logits[avail]
        m = np.max(avail_logits)
        probs = np.exp(avail_logits - m)
        probs = probs / np.sum(probs)
        pick = int(rng.choice(len(avail), p=probs))
        idx = int(avail[pick])
        chosen.append(idx)
        mask[idx] = False
    return tuple(chosen)


def _make_logits(x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    # Locally-balanced GWG logits; clip for numerical safety.
    # Slightly sharpened to favor high-gradient coordinates.
    logits = 0.65 * (1.0 - 2.0 * x) * grad
    return np.clip(logits, -30.0, 30.0)


def run_discrete_mcmc(
    log_prob_fn,
    grad_log_prob_fn,
    dim: int,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 1200,
    burn_in: int = 200,
) -> np.ndarray:
    """Run locally-balanced multi-flip GWG chains on a binary {0, 1}^D target.

    Returns:
        chains: Array of shape ``(n_chains, n_steps - burn_in, dim)`` in ``{0, 1}``.
    """
    rng = np.random.default_rng(seed)
    kept = n_steps - burn_in
    chains = np.zeros((n_chains, kept, dim), dtype=np.float64)

    # Mixture over flip sizes. Favor 1-2 flips; include 3 for larger dims.
    max_k = min(3, dim)
    if max_k == 1:
        k_choices = np.array([1])
        k_probs = np.array([1.0])
    elif max_k == 2:
        k_choices = np.array([1, 2])
        k_probs = np.array([0.55, 0.45])
    else:
        k_choices = np.array([1, 2, 3])
        k_probs = np.array([0.45, 0.35, 0.20])

    for c in range(n_chains):
        x = rng.integers(0, 2, size=(dim,)).astype(np.float64)
        lp = float(log_prob_fn(x))
        grad = np.asarray(grad_log_prob_fn(x), dtype=np.float64)

        for t in range(n_steps):
            k = int(rng.choice(k_choices, p=k_probs))
            fwd_logits = _make_logits(x, grad)
            indices = _sample_without_replacement(rng, fwd_logits, k)

            x_prop = x.copy()
            for i in indices:
                x_prop[i] = 1.0 - x_prop[i]

            lp_prop = float(log_prob_fn(x_prop))
            grad_prop = np.asarray(grad_log_prob_fn(x_prop), dtype=np.float64)
            rev_logits = _make_logits(x_prop, grad_prop)

            log_q_fwd = _log_prob_unordered_set(fwd_logits, indices)
            log_q_rev = _log_prob_unordered_set(rev_logits, indices)

            log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)
            if np.log(rng.uniform()) < log_alpha:
                x = x_prop
                lp = lp_prop
                grad = grad_prop

            if t >= burn_in:
                chains[c, t - burn_in] = x

    return chains
