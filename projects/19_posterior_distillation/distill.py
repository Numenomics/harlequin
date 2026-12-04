"""Posterior distillation: k-means init + sliced-quantile Lloyd refinement.

Strategy
--------
1. **Initialization** - weighted k-means (k-means++ + Lloyd on a subsample)
   gives a bulk-faithful coreset with cluster-mass weights.
2. **Sliced-quantile refinement** - the evaluation compares weighted quantile
   functions along random 1-D projections.  We refine particle positions by
   alternating:
     * ownership: per projection direction, each particle owns the quantile
       interval between midpoints of its weighted-CDF neighbours (matching the
       evaluator's midpoint convention);
     * update: each particle moves to the ridge-regularized least-squares
       compromise of the reference quantile-function averages over its owned
       intervals across all directions, solved in the span of the directions
       (batched K x K systems).
   This targets the sliced Wasserstein geometry directly instead of raw
   Euclidean quantization error.
3. **Moment calibration** - an exact per-dimension affine correction of the
   weighted mean and standard deviation closes the mean/variance term.
"""

from __future__ import annotations

import numpy as np

_M_PARTICLES = 50
_N_LLOYD = 25
_POOL_SIZE = 8000
_SEED = 0

# Sliced refinement parameters
_N_DIRS = 32          # directions per block (capped at D)
_N_BLOCKS = 12        # sequential blocks swept over the direction bank
_N_AXIS_PASSES = 2    # marginal-quantile + moment alternating passes
_REVERSE_SWEEP = True
_POOL_SIZE = 8000
_RIDGE = 1e-6
_Q_GRID = 512
_DAMP = 0.9


def _sq_dist_to_points(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances (n, k) via the Gram trick in float32."""
    x2 = np.einsum("ij,ij->i", x, x)[:, None]
    c2 = np.einsum("ij,ij->i", centroids, centroids)[None, :]
    d2 = x2 + c2 - 2.0 * (x @ centroids.T)
    return np.maximum(d2, 0.0)


def _sq_dist_to_one(x: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    diff = x - centroid[None, :]
    return np.einsum("ij,ij->i", diff, diff)


def _kmeans_pp_seeds(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    centroids = np.empty((k, x.shape[1]), dtype=x.dtype)
    centroids[0] = x[int(rng.integers(n))]
    min_d2 = _sq_dist_to_one(x, centroids[0])
    cum = np.cumsum(min_d2)
    for j in range(1, k):
        total = float(cum[-1])
        if not np.isfinite(total) or total <= 0.0:
            centroids[j] = x[int(rng.integers(n))]
        else:
            r = rng.random() * total
            centroids[j] = x[min(int(np.searchsorted(cum, r, side="right")), n - 1)]
        min_d2 = np.minimum(min_d2, _sq_dist_to_one(x, centroids[j]))
        cum = np.cumsum(min_d2)
    return centroids


def _lloyd(x: np.ndarray, centroids: np.ndarray, n_iter: int) -> np.ndarray:
    n, dim = x.shape
    m = centroids.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    for _ in range(n_iter):
        d2 = _sq_dist_to_points(x, centroids)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        counts = np.bincount(new_labels, minlength=m)
        sums = np.column_stack(
            [np.bincount(new_labels, weights=x[:, j], minlength=m) for j in range(dim)]
        )
        nonempty = counts > 0
        shifted = centroids.copy()
        shifted[nonempty] = sums[nonempty] / counts[nonempty, None]
        if not nonempty.all():
            point_d2 = d2[np.arange(n), new_labels]
            far = np.argsort(point_d2)[::-1]
            empties = np.flatnonzero(~nonempty)
            for rank, slot in enumerate(empties):
                shifted[slot] = x[far[rank % n]]
        scale = max(1.0, float(np.linalg.norm(centroids)))
        delta = float(np.linalg.norm(shifted - centroids))
        centroids = shifted
        labels = new_labels
        if delta < 1e-4 * scale:
            break
    return centroids


def _kmeans_init(arr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Weighted k-means coreset; returns (particles, mass weights)."""
    n_draws, dim = arr.shape
    m = _M_PARTICLES
    x32 = np.ascontiguousarray(arr, dtype=np.float32)
    pool_size = min(n_draws, max(m * 20, _POOL_SIZE))
    pool = np.ascontiguousarray(x32[rng.permutation(n_draws)[:pool_size]])
    centroids = _kmeans_pp_seeds(pool, m, rng)
    centroids = _lloyd(pool, centroids, _N_LLOYD)
    d2 = _sq_dist_to_points(x32, centroids)
    labels = np.argmin(d2, axis=1)
    counts = np.bincount(labels, minlength=m).astype(np.float64)
    sums = np.column_stack(
        [np.bincount(labels, weights=x32[:, j], minlength=m) for j in range(dim)]
    ).astype(np.float64)
    nonempty = counts > 0
    particles = centroids.astype(np.float64)
    particles[nonempty] = sums[nonempty] / counts[nonempty, None]
    weights = np.zeros(m, dtype=np.float64)
    weights[nonempty] = counts[nonempty]
    total = weights.sum()
    weights = weights / total if total > 0 and np.isfinite(total) else np.full(m, 1.0 / m)
    return particles, weights


def _ref_quantile_tables(
    arr: np.ndarray, dirs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-direction sorted reference projections and midpoint-CDF positions.

    Returns (proj_sorted (N, R), q_pos (N,), dirs) ready for fast point
    lookups of the empirical quantile function at arbitrary q per direction.
    """
    proj_sorted = np.sort(arr @ dirs, axis=0)  # (N, R)
    n = proj_sorted.shape[0]
    q_pos = (np.arange(n) + 0.5) / n
    return proj_sorted, q_pos, dirs


def _quantile_at(proj_sorted: np.ndarray, q_pos: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Empirical quantile function lookup: q (M, K) -> values (M, K)."""
    n_dirs = proj_sorted.shape[1]
    col_idx = np.arange(n_dirs)[None, :]
    hi = np.searchsorted(q_pos, q, side="right")
    hi = np.clip(hi, 1, q_pos.shape[0] - 1)
    lo = hi - 1
    q_lo = q_pos[lo]
    q_hi = q_pos[hi]
    frac = np.divide(
        q - q_lo, q_hi - q_lo, out=np.zeros_like(q), where=(q_hi - q_lo) > 0
    )
    v_lo = proj_sorted[lo, col_idx]
    v_hi = proj_sorted[hi, col_idx]
    return v_lo + frac * (v_hi - v_lo)


def _sliced_refine(
    particles: np.ndarray,
    weights: np.ndarray,
    proj_sorted: np.ndarray,
    q_pos: np.ndarray,
    dirs: np.ndarray,
) -> np.ndarray:
    """Sequential block sweeps of exact quantile-matching updates.

    Directions are processed in blocks of size ``min(D, N_DIRS)``.  Within a
    block, each particle's per-direction target is the reference quantile at
    its weighted-CDF position; the block system is exactly solvable in the
    direction span (K <= D), so every step is a consistent projection and the
    sweep is numerically stable.  A trust region caps the step size.
    """
    m, dim = particles.shape
    k_block = min(dim, dirs.shape[1], _N_DIRS)
    scale = float(np.std(particles)) + 1e-9
    max_step = 2.0 * scale
    n_blocks = dirs.shape[1] // k_block
    # Forward sweep then reverse sweep: later blocks overwrite earlier blocks'
    # matches, so re-visiting in reverse order re-balances the constraints.
    block_order = list(range(n_blocks)) + list(range(n_blocks - 2, -1, -1)) if _REVERSE_SWEEP else list(range(n_blocks))

    for blk in block_order:
        blk_dirs = dirs[:, blk * k_block : (blk + 1) * k_block]
        blk_sorted = proj_sorted[:, blk * k_block : (blk + 1) * k_block]
        proj = particles @ blk_dirs  # (M, K)
        order = np.argsort(proj, axis=0)
        w_sorted = weights[order]
        cdf = np.cumsum(w_sorted, axis=0) - 0.5 * w_sorted
        cdf /= cdf[-1] + 0.5 * w_sorted[-1]
        targets_sorted = _quantile_at(blk_sorted, q_pos, cdf)
        targets = np.empty_like(targets_sorted)
        np.put_along_axis(targets, order, targets_sorted, axis=0)

        gram = blk_dirs.T @ blk_dirs  # (K, K)
        resid = targets - proj  # (M, K)
        rhs = resid @ gram  # (M, K); solve (gram + lam I) v = rhs
        reg = _RIDGE * float(np.trace(gram)) / k_block + 1e-12
        v = np.linalg.solve((gram + reg * np.eye(k_block))[None, :, :], rhs[..., None])[..., 0]
        step = v @ blk_dirs.T  # (M, D)
        step_norm = np.linalg.norm(step, axis=1, keepdims=True)
        if step_norm.max() > max_step:
            step = step * np.minimum(1.0, max_step / np.maximum(step_norm, 1e-12))
        particles = particles + _DAMP * step

    return particles


def _moment_calibration(
    particles: np.ndarray, weights: np.ndarray, t_mean: np.ndarray, t_std: np.ndarray
) -> np.ndarray:
    """Exact per-dimension affine moment correction under fixed weights."""
    p_mean = weights @ particles
    p_var = weights @ (particles - p_mean[None, :]) ** 2
    p_std = np.sqrt(np.maximum(p_var, 0.0))
    ok = p_std > 1e-12
    scale = np.where(ok, t_std / np.where(ok, p_std, 1.0), 1.0)
    return (particles - p_mean[None, :]) * scale[None, :] + t_mean[None, :]


def _axis_quantile_pass(
    particles: np.ndarray,
    weights: np.ndarray,
    ref_sorted_cols: np.ndarray,
    q_pos_ref: np.ndarray,
) -> np.ndarray:
    """Exact per-coordinate marginal quantile matching (axis-direction blocks).

    For each coordinate the particle coordinates are re-sorted and moved to the
    reference marginal quantiles at their weighted-CDF positions, which is the
    axis-direction instance of the sliced update (Gram = identity).
    """
    m, dim = particles.shape
    for j in range(dim):
        coords = particles[:, j].copy()
        order = np.argsort(coords, kind="stable")
        w_sorted = weights[order]
        cdf = np.cumsum(w_sorted) - 0.5 * w_sorted
        cdf /= cdf[-1] + 0.5 * w_sorted[-1]
        targets = np.interp(cdf, q_pos_ref, ref_sorted_cols[:, j])
        particles[order, j] = targets
    return particles


def distill_posterior(
    samples: np.ndarray,
    log_prob: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress a 20,000-draw MCMC chain into M = 50 weighted super-particles."""
    del log_prob
    arr = np.asarray(samples, dtype=np.float64)
    n_draws, dim = arr.shape
    rng = np.random.default_rng(_SEED)

    if n_draws <= _M_PARTICLES:
        reps = int(np.ceil(_M_PARTICLES / max(n_draws, 1)))
        particles = np.repeat(arr, reps, axis=0)[:_M_PARTICLES].copy()
        if reps > 1:
            particles += rng.normal(0.0, 1e-9, size=particles.shape)
        weights = np.full(_M_PARTICLES, 1.0 / _M_PARTICLES)
        weights /= weights.sum()
        return particles, weights

    particles, weights = _kmeans_init(arr, rng)

    # Internal projection directions: a bank of sequential blocks (independent
    # of the evaluator's own random grid).  Reference quantile tables come
    # from the same pooled subsample used for k-means.
    k_block = min(dim, _N_DIRS)
    dirs = rng.standard_normal((dim, _N_BLOCKS * k_block))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
    pool_size = min(n_draws, max(_M_PARTICLES * 20, _POOL_SIZE))
    pool_idx = rng.permutation(n_draws)[:pool_size]
    pool32 = np.ascontiguousarray(arr[pool_idx], dtype=np.float32)
    proj_sorted, q_pos, _ = _ref_quantile_tables(pool32, dirs)

    particles = _sliced_refine(particles, weights, proj_sorted, q_pos, dirs)

    # Marginal quantile + moment alternating passes: axis matching pins the
    # per-coordinate quantiles (incl. 5%/95% tails), calibration pins mean/std.
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    ref_sorted_cols = np.sort(arr32, axis=0)
    q_pos_ref = (np.arange(n_draws) + 0.5) / n_draws
    t_mean = arr.mean(axis=0)
    t_std = arr.std(axis=0) + 1e-12
    for step in ("axis", "cal", "axis"):
        if step == "axis":
            particles = _axis_quantile_pass(particles, weights, ref_sorted_cols, q_pos_ref)
        else:
            particles = _moment_calibration(particles, weights, t_mean, t_std)

    weights = np.clip(weights, 0.0, None)
    weights = weights / weights.sum()
    return particles, weights
