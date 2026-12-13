"""[MUTABLE] Zero-Waste MCMC Trace Recycling estimator for 96_zero_waste_recycle.

Zero-waste recycling of the full raw HMC trace
``(warmup_draws, post_draws, proposed_draws, accept_probs, log_p_vals)``:

1. Rao-Blackwellized Metropolis-Hastings recycling: every post-warmup
   transition ``t`` contributes the proposed state with weight ``alpha_t`` and
   the previous state with weight ``1 - alpha_t``, realizing the exact
   conditional expectation ``E[f(X_{t+1}) | X_t, X_prop]``.
2. Stationary warmup-tail extraction: ``_stationary_warmup_cutoff`` scans
   candidate cutoffs ``k >= n_warm // 4`` and selects the earliest ``k*`` for
   which every subsequent warmup block and the full suffix ``warm[:, k*:, :]``
   pass pooled Geweke mean/variance checks against ``post_draws`` and do not
   degrade split-Rhat of the combined chains. Only the verified stationary tail
   ``warm[:, k*:, :]`` is recycled; if no suffix passes, warmup is omitted and
   the estimator falls back cleanly to exact RB-MH recycling.
3. Valid normalized non-negative weights summing to 1.
"""

from __future__ import annotations

import numpy as np

# --- Automated stationarity detection settings --------------------------------
_ACT_INFLATION = 4.0   # conservative autocorrelation inflation for effective n
_BLOCK_MEAN_Z = 2.2    # per-block Geweke mean z-score threshold
_BLOCK_VAR_Z = 3.0     # per-block Geweke log-variance z-score threshold
_TAIL_MEAN_Z = 2.0     # full-tail Geweke mean z-score threshold
_TAIL_VAR_Z = 2.8      # full-tail Geweke log-variance z-score threshold
_RHAT_FLOOR = 1.08     # baseline split-Rhat allowance
_RHAT_MARGIN = 0.03    # max allowed split-Rhat increase over post_draws alone
_VAR_EPS = 1e-12


def _split_rhat(chains: np.ndarray) -> float:
    """Maximum split-Rhat across dimensions for chains of shape (M, N, D)."""
    _, n, _ = chains.shape
    half = n // 2
    if half < 4:
        return float("inf")
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    _, n_sub, _ = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    within = chain_vars.mean(axis=0)
    between = n_sub * chain_means.var(axis=0, ddof=1)
    var_hat = ((n_sub - 1.0) / n_sub) * within + (1.0 / n_sub) * between
    rhat = np.sqrt(var_hat / np.maximum(within, _VAR_EPS))
    return float(np.max(rhat))


def _geweke_discrepancy(segment: np.ndarray, post: np.ndarray) -> tuple[float, float]:
    """Pooled two-sample mean and log-variance z-scores of segment vs post."""
    seg_flat = segment.reshape(-1, segment.shape[2])
    post_flat = post.reshape(-1, post.shape[2])
    n_seg = max(seg_flat.shape[0] / _ACT_INFLATION, 1.0)
    n_post = max(post_flat.shape[0] / _ACT_INFLATION, 1.0)

    mu_seg = seg_flat.mean(axis=0)
    mu_post = post_flat.mean(axis=0)
    se = np.sqrt(seg_flat.var(axis=0, ddof=1) / n_seg + post_flat.var(axis=0, ddof=1) / n_post)
    z_mean = float(np.max(np.abs(mu_seg - mu_post) / (se + _VAR_EPS)))

    log_var = 0.5 * np.log(
        (seg_flat.var(axis=0, ddof=1) + _VAR_EPS)
        / (post_flat.var(axis=0, ddof=1) + _VAR_EPS)
    )
    se_log_var = np.sqrt(0.5 / n_seg + 0.5 / n_post)
    z_var = float(np.max(np.abs(log_var) / (se_log_var + _VAR_EPS)))
    return z_mean, z_var


def _stationary_warmup_cutoff(warm: np.ndarray, post: np.ndarray) -> int | None:
    """Find earliest warmup cutoff k* >= n_warm // 4 with a stationary tail.

    Requires every block in warm[:, k*:, :] and the full tail warm[:, k*:, :]
    to match post_draws in mean and variance, and requires split-Rhat of the
    combined [tail, post] chains to stay within tolerance of post_draws alone.
    Returns None if no suffix passes.
    """
    _, n_warm, _ = warm.shape
    block = max(8, n_warm // 8)
    k_min = max(1, n_warm // 4)
    if n_warm - k_min < block:
        return None

    rh_post = _split_rhat(post)
    rh_limit = max(_RHAT_FLOOR, rh_post + _RHAT_MARGIN)
    stride = max(1, block // 2)

    for k in range(k_min, n_warm - block + 1, stride):
        blocks_ok = True
        for b_start in range(k, n_warm - block + 1, block):
            zm, zv = _geweke_discrepancy(warm[:, b_start : b_start + block, :], post)
            if zm > _BLOCK_MEAN_Z or zv > _BLOCK_VAR_Z:
                blocks_ok = False
                break
        if not blocks_ok:
            continue

        tail = warm[:, k:, :]
        zm_tail, zv_tail = _geweke_discrepancy(tail, post)
        if zm_tail > _TAIL_MEAN_Z or zv_tail > _TAIL_VAR_Z:
            continue

        rh_comb = _split_rhat(np.concatenate([tail, post], axis=1))
        if rh_comb > rh_limit:
            continue

        return k
    return None


def recycle_trace(
    warmup_draws: np.ndarray,
    post_draws: np.ndarray,
    proposed_draws: np.ndarray,
    accept_probs: np.ndarray,
    log_p_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-waste Rao-Blackwellized recycling of a raw HMC trace.

    Returns ``(particles, weights)``: the RB-MH mixture of proposed and
    previous states over all post-warmup transitions, augmented by the
    verified stationary warmup tail ``warm[:, k*:, :]`` when detected.
    """
    del log_p_vals  # unused: recycling needs only states and MH probabilities

    post = np.asarray(post_draws, dtype=np.float64)
    prop = np.asarray(proposed_draws, dtype=np.float64)
    alpha = np.clip(np.asarray(accept_probs, dtype=np.float64), 0.0, 1.0)
    warm = np.asarray(warmup_draws, dtype=np.float64)

    if post.ndim != 3 or post.shape[0] == 0 or post.shape[1] == 0:
        raise ValueError(f"post_draws must have shape (n_chains, n_samples, dim), got {post.shape}")

    _, _, dim = post.shape

    # State preceding each post-warmup transition (warmup end leads transition 0).
    prev = np.empty_like(post)
    if warm.ndim == 3 and warm.shape[1] > 0:
        prev[:, 0] = warm[:, -1]
    else:
        prev[:, 0] = post[:, 0]
    prev[:, 1:] = post[:, :-1]

    # Rao-Blackwellized MH recycling of every post-warmup transition.
    a_flat = alpha.reshape(-1)
    particle_blocks = [prop.reshape(-1, dim), prev.reshape(-1, dim)]
    weight_blocks = [a_flat, 1.0 - a_flat]

    # Recycle only the verified stationary tail of warmup_draws.
    if warm.ndim == 3 and warm.shape[1] >= 8:
        k_star = _stationary_warmup_cutoff(warm, post)
        if k_star is not None:
            warm_tail = warm[:, k_star:, :].reshape(-1, dim)
            particle_blocks.append(warm_tail)
            weight_blocks.append(np.ones(warm_tail.shape[0], dtype=np.float64))

    particles = np.concatenate(particle_blocks, axis=0)
    weights = np.concatenate(weight_blocks, axis=0)

    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        weights = np.full(particles.shape[0], 1.0 / particles.shape[0], dtype=np.float64)
    else:
        weights = weights / total
    return particles, weights
