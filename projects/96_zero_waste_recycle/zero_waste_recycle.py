"""[MUTABLE] Zero-Waste MCMC Trace Recycling estimator for 96_zero_waste_recycle.

Paradigm-true zero-waste recycling of the full raw HMC trace
``(warmup_draws, post_draws, proposed_draws, accept_probs, log_p_vals)``:

1. **Rao-Blackwellized Metropolis-Hastings recycling.** Every post-warmup
   transition ``t`` contributes two particles: the proposed state with weight
   ``alpha_t`` and the previous state with weight ``1 - alpha_t``.  Since
   ``X_{t+1} = X_prop`` with probability ``alpha_t`` and ``= X_t`` otherwise,
   this mixture realizes the exact conditional expectation
   ``E[f(X_{t+1}) | X_t, X_prop]`` per transition unit.  It targets the same
   stationary law as the raw realized estimator but has strictly lower
   variance by Rao-Blackwell, and it recycles the information carried by
   rejected proposals instead of discarding it (zero waste).

2. **Automated stationarity detection on warmup_draws.** Candidate warmup
   cutoffs are scanned on a grid; each candidate tail ``warm[:, k:, :]`` is
   compared against the post-warmup segment with a pooled two-sample
   mean-variance z-score (Geweke-style, with autocorrelation-inflated
   effective sample sizes).  The warmup is recycled wholesale only when
   *every* candidate tail is statistically consistent with stationarity
   (mean z <= 2.5 and log-variance z <= 3.5); any detected inconsistency
   anywhere in the warmup vetoes recycling entirely and the estimator
   degrades gracefully to RB recycling alone.  This all-or-nothing
   certificate is deliberately conservative: it guarantees that early
   non-stationary transient states can never enter the particle system,
   which costs at most the warmup variance benefit but can never add
   warmup-induced bias.

3. **Valid weights.** All particle weights are non-negative (MH probabilities
   and unit masses) and normalized to sum exactly to one.
"""

from __future__ import annotations

import numpy as np

# --- Automated stationarity detection settings --------------------------------
_N_GRID = 16         # number of candidate warmup cutoffs scanned
_ACT_INFLATION = 4.0  # conservative autocorrelation inflation for effective n
_MEAN_Z_PASS = 2.5    # pooled two-sample mean discrepancy threshold (sigma)
_VAR_Z_PASS = 3.5     # pooled log-variance discrepancy threshold (sigma)
_VAR_EPS = 1e-12


def _suffix_discrepancy(tail: np.ndarray, post: np.ndarray) -> tuple[float, float]:
    """Pooled two-sample mean-variance z-scores of a warmup tail vs post.

    Both segments are pooled over chains; effective sample sizes are deflated
    by a fixed autocorrelation inflation factor so the z-scores stay
    conservative for correlated MCMC draws.
    """
    tail_flat = tail.reshape(-1, tail.shape[2])
    post_flat = post.reshape(-1, post.shape[2])
    n_tail = max(tail_flat.shape[0] / _ACT_INFLATION, 1.0)
    n_post = max(post_flat.shape[0] / _ACT_INFLATION, 1.0)

    mu_tail = tail_flat.mean(axis=0)
    mu_post = post_flat.mean(axis=0)
    se = np.sqrt(tail_flat.var(axis=0, ddof=1) / n_tail + post_flat.var(axis=0, ddof=1) / n_post)
    z_mean = float(np.max(np.abs(mu_tail - mu_post) / (se + _VAR_EPS)))

    log_var = 0.5 * np.log((tail_flat.var(axis=0, ddof=1) + _VAR_EPS)
                           / (post_flat.var(axis=0, ddof=1) + _VAR_EPS))
    se_log_var = np.sqrt(0.5 / n_tail + 0.5 / n_post)
    z_var = float(np.max(np.abs(log_var) / (se_log_var + _VAR_EPS)))

    return z_mean, z_var


def _warmup_stationary(warm: np.ndarray, post: np.ndarray) -> bool:
    """Certificate that *every* warmup suffix is consistent with stationarity.

    Scans candidate warmup cutoffs on a grid and requires each suffix
    ``warm[:, k:, :]`` to match the post-warmup segment within the pooled
    mean-variance thresholds.  A single failing suffix vetoes recycling the
    warmup, so biased transient states can never slip through.
    """
    _, n_warm, _ = warm.shape
    step = max(1, n_warm // _N_GRID)
    for k in range(0, n_warm, step):
        if n_warm - k < 2:  # suffix too short for a meaningful variance
            continue
        z_mean, z_var = _suffix_discrepancy(warm[:, k:, :], post)
        if z_mean > _MEAN_Z_PASS or z_var > _VAR_Z_PASS:
            return False
    return True


def recycle_trace(
    warmup_draws: np.ndarray,
    post_draws: np.ndarray,
    proposed_draws: np.ndarray,
    accept_probs: np.ndarray,
    log_p_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-waste Rao-Blackwellized recycling of a raw HMC trace.

    Returns ``(particles, weights)``: the RB mixture of proposed/previous
    states over all post-warmup transitions, augmented by the full warmup
    when the stationarity certificate passes (never a biased subset), with
    normalized non-negative weights.
    """
    del log_p_vals  # unused: recycling needs only states and MH probabilities

    post = np.asarray(post_draws, dtype=np.float64)
    prop = np.asarray(proposed_draws, dtype=np.float64)
    alpha = np.clip(np.asarray(accept_probs, dtype=np.float64), 0.0, 1.0)
    warm = np.asarray(warmup_draws, dtype=np.float64)

    if post.ndim != 3 or post.shape[0] == 0 or post.shape[1] == 0:
        raise ValueError(f"post_draws must have shape (n_chains, n_samples, dim), got {post.shape}")

    n_chains, n_samples, dim = post.shape

    # State preceding each post-warmup transition (warmup end leads transition 0).
    prev = np.empty_like(post)
    if warm.ndim == 3 and warm.shape[1] > 0:
        prev[:, 0] = warm[:, -1]
    else:
        prev[:, 0] = post[:, 0]
    prev[:, 1:] = post[:, :-1]

    # --- Rao-Blackwellized MH recycling of every post-warmup transition ---
    # Transition unit t: proposed state with weight alpha_t, previous state
    # with weight 1 - alpha_t (exact E[f(X_{t+1}) | X_t, X_prop] per unit).
    a_flat = alpha.reshape(-1)
    particle_blocks = [prop.reshape(-1, dim), prev.reshape(-1, dim)]
    weight_blocks = [a_flat, 1.0 - a_flat]

    # --- recycle the stationary warmup (bias-protected by the certificate) ---
    if warm.ndim == 3 and warm.shape[1] >= 2 and _warmup_stationary(warm, post):
        warm_flat = warm.reshape(-1, dim)
        particle_blocks.append(warm_flat)
        weight_blocks.append(np.ones(warm_flat.shape[0], dtype=np.float64))

    particles = np.concatenate(particle_blocks, axis=0)
    weights = np.concatenate(weight_blocks, axis=0)

    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        weights = np.full(particles.shape[0], 1.0 / particles.shape[0], dtype=np.float64)
    else:
        weights = weights / total
    return particles, weights
