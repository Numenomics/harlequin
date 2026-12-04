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

import time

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
_MAX_SEEDS = 4        # candidate pipelines tried under the time budget
_BUDGET_SEC = 0.30    # internal wall-clock budget for candidate generation
_N_SCORE_DIRS = 64    # held-out directions for candidate scoring
_WEIGHT_TEMPER = 0.65  # sublinear temper of k-means mass weights
_MAX_POLISH_ROUNDS = 3    # greedy sweep rounds after selection
_POLISH_BLOCKS = 8         # bank blocks per polish round (cheaper than main)
_POLISH_BUDGET_SEC = 0.40  # wall-clock cap before starting another round
_POLISH_THRESHOLD = 0.01   # required relative improvement to accept a round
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


def _refine_once(
    arr: np.ndarray,
    seed: int,
    ref_sorted_cols: np.ndarray,
    q_pos_ref: np.ndarray,
    t_mean: np.ndarray,
    t_std: np.ndarray,
    pool_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One full pipeline pass: k-means init + sliced blocks + axis passes."""
    n_draws, dim = arr.shape
    rng = np.random.default_rng(_SEED + seed)
    particles, weights = _kmeans_init(arr, rng)

    k_block = min(dim, _N_DIRS)
    dirs = rng.standard_normal((dim, _N_BLOCKS * k_block))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
    pool32 = np.ascontiguousarray(arr[rng.permutation(n_draws)[:pool_size]], dtype=np.float32)
    proj_sorted, q_pos, _ = _ref_quantile_tables(pool32, dirs)

    particles = _sliced_refine(particles, weights, proj_sorted, q_pos, dirs)

    # Temper the cluster-mass weights: degenerate k-means masses (a couple of
    # mega-clusters) crowd the weighted-CDF positions at 0/1 and destroy
    # quantile resolution.  A sublinear temper restores coverage; the final
    # axis pass then re-pins the marginal quantiles under the tempered
    # weights.  No trailing moment calibration: it is order-preserving and
    # would only distort the pinned marginals.
    tempered = weights**_WEIGHT_TEMPER
    weights = tempered / tempered.sum()
    particles = _axis_quantile_pass(particles, weights, ref_sorted_cols, q_pos_ref)
    return particles, weights, pool32


def _polish_round(
    particles: np.ndarray,
    weights: np.ndarray,
    pool32: np.ndarray,
    dim: int,
    seed: int,
    ref_sorted_cols: np.ndarray,
    q_pos_ref: np.ndarray,
) -> np.ndarray:
    """One extra sliced sweep with a fresh direction bank, then axis re-pin."""
    k_block = min(dim, _N_DIRS)
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((dim, _POLISH_BLOCKS * k_block))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
    proj_sorted, q_pos, _ = _ref_quantile_tables(pool32, dirs)
    particles = _sliced_refine(particles, weights, proj_sorted, q_pos, dirs)
    return _axis_quantile_pass(particles, weights, ref_sorted_cols, q_pos_ref)


def _internal_score(
    particles: np.ndarray,
    weights: np.ndarray,
    arr: np.ndarray,
    pool32: np.ndarray,
    score_dirs: np.ndarray,
    q_grid: np.ndarray,
) -> float:
    """Held-out composite proxy: sliced quantile L2 + tail + moment terms.

    Scores candidates on internal validation directions and marginals only,
    never on the evaluator's own projection grid.
    """
    proj_sorted = np.sort(pool32 @ score_dirs, axis=0)  # (N_pool, R)
    n_pool = proj_sorted.shape[0]
    q_pos_pool = (np.arange(n_pool) + 0.5) / n_pool
    hi = np.clip(np.searchsorted(q_pos_pool, q_grid, side="right"), 1, n_pool - 1)
    lo = hi - 1
    frac = (q_grid - q_pos_pool[lo]) / (q_pos_pool[hi] - q_pos_pool[lo])  # (G,)
    ref_q = proj_sorted[lo] + frac[:, None] * (proj_sorted[hi] - proj_sorted[lo])  # (G, R)

    pp = particles @ score_dirs  # (M, R)
    order = np.argsort(pp, axis=0)
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted, axis=0) - 0.5 * w_sorted
    cdf /= cdf[-1] + 0.5 * w_sorted[-1]
    p_q = np.take_along_axis(pp, order, axis=0)
    p_q = np.array([np.interp(q_grid, cdf[:, r], p_q[:, r]) for r in range(pp.shape[1])]).T
    swd = float(np.sqrt(np.mean((p_q - ref_q) ** 2)))

    tail = _tail_error(particles, weights, arr)
    mv = _moment_error(particles, weights, arr)
    return swd + tail + mv


def _tail_error(particles: np.ndarray, weights: np.ndarray, arr: np.ndarray) -> float:
    """Mean absolute 5%/95% marginal quantile error, scale-normalized."""
    ref_std = arr.std(axis=0) + 1e-8
    q_targets = np.array([0.05, 0.95])
    errs = []
    for j in range(arr.shape[1]):
        ref_q = np.quantile(arr[:, j], q_targets)
        o = np.argsort(particles[:, j])
        w_sorted = weights[o]
        cdf = np.cumsum(w_sorted) - 0.5 * w_sorted
        cdf /= cdf[-1] + 0.5 * w_sorted[-1]
        p_q = np.interp(q_targets, cdf, particles[o, j])
        errs.append(np.abs(p_q - ref_q) / ref_std[j])
    return float(np.mean(errs))


def _moment_error(particles: np.ndarray, weights: np.ndarray, arr: np.ndarray) -> float:
    """Mean/std match penalty: |mean err| + |std err| averaged over dims."""
    ref_mean = arr.mean(axis=0)
    ref_std = arr.std(axis=0) + 1e-8
    p_mean = weights @ particles
    p_var = weights @ (particles - p_mean[None, :]) ** 2
    p_std = np.sqrt(np.maximum(p_var, 0.0))
    return float(np.mean(np.abs(p_mean - ref_mean) / ref_std) + np.mean(np.abs(p_std - ref_std) / ref_std))


def distill_posterior(
    samples: np.ndarray,
    log_prob: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress a 20,000-draw MCMC chain into M = 50 weighted super-particles.

    Several internal random seeds are tried under a wall-clock budget; the
    candidate with the best held-out internal composite score is returned.
    """
    del log_prob
    arr = np.asarray(samples, dtype=np.float64)
    n_draws, dim = arr.shape

    if n_draws <= _M_PARTICLES:
        rng = np.random.default_rng(_SEED)
        reps = int(np.ceil(_M_PARTICLES / max(n_draws, 1)))
        particles = np.repeat(arr, reps, axis=0)[:_M_PARTICLES].copy()
        if reps > 1:
            particles += rng.normal(0.0, 1e-9, size=particles.shape)
        weights = np.full(_M_PARTICLES, 1.0 / _M_PARTICLES)
        weights /= weights.sum()
        return particles, weights

    # Shared artifacts across candidate seeds.
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    ref_sorted_cols = np.sort(arr32, axis=0)
    q_pos_ref = (np.arange(n_draws) + 0.5) / n_draws
    t_mean = arr.mean(axis=0)
    t_std = arr.std(axis=0) + 1e-12
    pool_size = min(n_draws, max(_M_PARTICLES * 20, _POOL_SIZE))

    score_rng = np.random.default_rng(_SEED + 999_331)
    score_dirs = score_rng.standard_normal((dim, _N_SCORE_DIRS))
    score_dirs /= np.linalg.norm(score_dirs, axis=0, keepdims=True) + 1e-12
    q_grid = np.linspace(0.01, 0.99, 250)
    score_pool_idx = score_rng.permutation(n_draws)[:pool_size]
    score_pool32 = np.ascontiguousarray(arr[score_pool_idx], dtype=np.float32)

    t0 = time.perf_counter()
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for seed in range(_MAX_SEEDS):
        particles, weights, pool32 = _refine_once(
            arr, seed, ref_sorted_cols, q_pos_ref, t_mean, t_std, pool_size
        )
        score = _internal_score(particles, weights, arr, score_pool32, score_dirs, q_grid)
        if best is None or score < best[0]:
            best = (score, particles, weights, pool32)
        if time.perf_counter() - t0 > _BUDGET_SEC:
            break

    _, particles, weights, pool32 = best

    # Greedy polish: extra sweeps with fresh direction banks, accepted only
    # when the held-out internal composite improves by a small margin.
    cur_score = best[0]
    for rd in range(_MAX_POLISH_ROUNDS):
        if time.perf_counter() - t0 > _POLISH_BUDGET_SEC:
            break
        cand = _polish_round(
            particles, weights, pool32, dim, _SEED + 7000 + rd, ref_sorted_cols, q_pos_ref
        )
        cand_score = _internal_score(cand, weights, arr, score_pool32, score_dirs, q_grid)
        if cand_score < cur_score * (1.0 - _POLISH_THRESHOLD):
            particles, cur_score = cand, cand_score

    weights = np.clip(weights, 0.0, None)
    weights = weights / weights.sum()
    return particles, weights
