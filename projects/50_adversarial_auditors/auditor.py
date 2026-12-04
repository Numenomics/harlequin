"""Baseline adversarial MCMC auditor using passive KSD and score-norm diagnostics.

This is the mutable solver file for ``projects/50_adversarial_auditors/``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


def _compute_rbf_ksd(x: np.ndarray, scores: np.ndarray) -> float:
    """Compute V-statistic RBF Kernelized Stein Discrepancy.

    Args:
        x: Subsampled draws of shape ``(M, D)``.
        scores: Target score vectors ``grad log p(x)`` of shape ``(M, D)``.

    Returns:
        Non-negative scalar KSD^2 estimate.
    """
    m, dim = x.shape
    diff = x[:, None, :] - x[None, :, :]  # (M, M, D)
    sq_dist = np.sum(diff**2, axis=-1)  # (M, M)

    # Median heuristic bandwidth
    triu_idx = np.triu_indices(m, k=1)
    med = float(np.median(sq_dist[triu_idx])) if m > 1 else 1.0
    h2 = max(med, 1e-8)

    k = np.exp(-sq_dist / (2.0 * h2))  # (M, M)

    # Stein kernel u_p(x, y) = s(x)^T s(y) k(x, y)
    #   + s(x)^T grad_y k(x, y) + s(y)^T grad_x k(x, y) + trace(grad_x grad_y k(x, y))
    s_dot_s = scores @ scores.T
    # grad_x k(x, y) = -k(x, y) * (x - y) / h2
    # grad_y k(x, y) = +k(x, y) * (x - y) / h2
    s_x_diff = np.einsum("id,ijd->ij", scores, diff) / h2
    s_y_diff = np.einsum("jd,ijd->ij", scores, diff) / h2
    trace_term = (dim / h2 - sq_dist / (h2**2))

    u = k * (s_dot_s + s_x_diff - s_y_diff + trace_term)
    # V-statistic (non-negative)
    ksd2 = float(np.mean(u))
    return max(0.0, ksd2)


def audit_chain(samples: np.ndarray, target: CountedTarget) -> float:
    """Score a candidate MCMC output for subtle convergence failures.

    Args:
        samples: Candidate draws of shape ``(C, N, D)`` or ``(N, D)``.
        target: ``CountedTarget`` with strict budget (``max_evals = 500``).

    Returns:
        Probability-like failure score ``p_broken`` in ``[0.0, 1.0]`` where
        higher values indicate a broken/unconverged chain.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    c, n, dim = arr.shape

    # Subsample evenly across chains to stay well within max_evals = 500.
    max_budget = target.max_evals if target.max_evals is not None else 500
    n_per_chain = max(1, min(16, (max_budget // 2) // c))
    idx = np.linspace(0, n - 1, n_per_chain, dtype=int)
    x_sub = arr[:, idx, :].reshape(-1, dim)  # (M, D)

    scores = np.empty_like(x_sub)
    for i in range(len(x_sub)):
        g = target.grad_log_prob(jnp.asarray(x_sub[i]))
        scores[i] = np.asarray(g, dtype=np.float64)

    # Guard against non-finite gradients on extreme/broken samples
    finite_mask = np.all(np.isfinite(scores), axis=1)
    if not np.all(finite_mask):
        return 0.99

    ksd2 = _compute_rbf_ksd(x_sub, scores)
    ksd_norm = np.sqrt(ksd2) / max(np.sqrt(dim), 1.0)

    # Basic score norm diagnostic
    score_norms = np.linalg.norm(scores, axis=1) / np.sqrt(dim)
    mean_score_norm = float(np.mean(score_norms))

    # Map to [0, 1] via smooth calibration
    raw_signal = 0.5 * np.log1p(ksd_norm) + 0.1 * np.log1p(mean_score_norm) - 1.5
    p_broken = float(1.0 / (1.0 + np.exp(-np.clip(raw_signal, -20.0, 20.0))))
    return float(np.clip(p_broken, 0.0, 1.0))
