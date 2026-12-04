"""Adaptive coarse-to-fine Born-rule Haar tree density for Project 60.

Zero gradients. A dyadic tree is grown greedily: each split evaluates the
target only at the 2^D children centres (the Haar scaling samples), converts
the density to Born amplitudes ``sqrt(p)``, measures the local wavelet detail
as the normalized amplitude spread across the children, and refines leaves
ranked by estimated mass with a detail bonus. All 2^D children are created at
once, so a corner mode that a single-axis split cannot see is still reached.

Sampling walks the tree with exact child-normalized (Born-rule) transition
probabilities and then draws uniformly inside the leaf box; ``log_q`` returns
the exact piecewise-constant density of that same tree. Both are i.i.d. and
normalized by construction. Up to 7,952 target evaluations are spent building
the tree; the harness reserves the remaining 2,048 for IS polishing.
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy.special import logsumexp

# 10,000 total minus 2,048 IS draws.
_FIT_BUDGET = 10_000 - 2048
_DETAIL_WEIGHT = 0.01
_DETAIL_FLOOR = 0.05


def fit_wavelet_tree(target, seed: int = 0) -> dict:
    """Grow an adaptive Born-rule dyadic tree and return exact q-sample / log-q."""
    dim = int(target.dim)
    bounds = np.asarray(target.bounds, dtype=np.float64)
    root_lo = bounds[:, 0].copy()
    root_hi = bounds[:, 1].copy()
    vol_root = float(np.prod(root_hi - root_lo))
    n_child = 1 << dim

    # Bit d of the child index selects the upper half on axis d.
    axes = np.arange(dim)
    bits = ((np.arange(n_child)[:, None] >> (dim - 1 - axes)[None, :]) & 1).astype(np.float64)
    powers = (1 << (dim - 1 - axes)).astype(np.int64)

    lo_list = [root_lo]
    hi_list = [root_hi]
    child_start = [-1]  # -1 marks a leaf; otherwise first child index
    logm_list = [None]  # log mass of a leaf (log p(centre) + log volume)
    depth_list = [0]

    lp0 = float(np.asarray(target.log_prob_batch((0.5 * (root_lo + root_hi))[None, :]))[0])
    logm_list[0] = lp0 + np.log(vol_root)
    evals = 1
    heap = [(-(logm_list[0] + np.log(_DETAIL_FLOOR)), 0)]

    while evals + n_child <= _FIT_BUDGET:
        if not heap:
            break
        _, i = heapq.heappop(heap)
        if child_start[i] >= 0:
            continue

        li, hi = lo_list[i], hi_list[i]
        mid = 0.5 * (li + hi)
        child_lo = np.where(bits > 0, mid[None, :], li[None, :])
        child_hi = np.where(bits > 0, hi[None, :], mid[None, :])
        centers = 0.5 * (child_lo + child_hi)
        lps = np.asarray(target.log_prob_batch(centers), dtype=np.float64)
        evals += n_child

        vol_child = float(np.prod(hi - li)) / float(n_child)
        logm = lps + np.log(vol_child)
        amps = np.exp(0.5 * lps)  # Born-rule amplitudes sqrt(p)
        det = float((amps.max() - amps.min()) / (amps.max() + amps.min() + 1e-300))

        start = len(lo_list)
        child_start[i] = start
        child_start.extend([-1] * n_child)
        logm_list[i] = None
        logm_list.extend(list(logm))
        lo_list.extend(list(child_lo))
        hi_list.extend(list(child_hi))
        depth_list.extend([depth_list[i] + 1] * n_child)

        boost = _DETAIL_WEIGHT * det + _DETAIL_FLOOR
        for k in range(n_child):
            heapq.heappush(heap, (-(float(logm[k]) + np.log(boost)), start + k))

    n = len(lo_list)
    lo_a = np.stack(lo_list)
    hi_a = np.stack(hi_list)
    mid_a = 0.5 * (lo_a + hi_a)
    child_a = np.asarray(child_start, dtype=np.int64)

    # Unnormalized node masses; children are appended after their parent, so a
    # single reverse pass accumulates the leaf masses exactly.
    leaf_ids = np.where(child_a < 0)[0]
    mass = np.zeros(n, dtype=np.float64)
    mass[leaf_ids] = np.exp(np.asarray([logm_list[j] for j in leaf_ids], dtype=np.float64))
    for j in range(n - 1, -1, -1):
        if child_a[j] >= 0:
            s = child_a[j]
            mass[j] = float(np.sum(mass[s : s + n_child]))

    logm_leaf = np.asarray([logm_list[j] for j in leaf_ids], dtype=np.float64)
    logm_leaf = logm_leaf - float(logsumexp(logm_leaf))
    leaf_vol = np.prod(hi_a[leaf_ids] - lo_a[leaf_ids], axis=1)
    log_density = np.full(n, -np.inf, dtype=np.float64)
    log_density[leaf_ids] = logm_leaf - np.log(leaf_vol)
    max_depth = int(max(depth_list))
    child_offset = np.arange(n_child, dtype=np.int64)

    def sample(n_samples: int, s: int = 0) -> np.ndarray:
        """i.i.d. draws: Born-rule descent, then uniform inside the leaf box."""
        n_samples = int(n_samples)
        rng = np.random.default_rng(s)
        idx = np.zeros(n_samples, dtype=np.int64)
        for _ in range(max_depth):
            cur = idx
            internal = child_a[cur] >= 0
            if not np.any(internal):
                break
            starts = child_a[cur]
            cm = mass[starts[:, None] + child_offset[None, :]]
            cum = np.cumsum(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-300), axis=1)
            u = rng.random(n_samples)[:, None]
            k = np.minimum(np.sum(u > cum, axis=1), n_child - 1)
            idx = np.where(internal, starts + k, cur)
        lb, hb = lo_a[idx], hi_a[idx]
        return lb + rng.random((n_samples, dim)) * (hb - lb)

    def log_q(x: np.ndarray) -> np.ndarray:
        """Exact normalized log density of the tree's piecewise-constant q."""
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        n_x = arr.shape[0]
        in_box = np.all((arr >= root_lo[None, :]) & (arr <= root_hi[None, :]), axis=-1)
        idx = np.zeros(n_x, dtype=np.int64)
        for _ in range(max_depth):
            cur = idx
            internal = child_a[cur] >= 0
            if not np.any(internal):
                break
            k = (arr >= mid_a[cur]).astype(np.int64) @ powers
            idx = np.where(internal, child_a[cur] + k, cur)
        return np.where(in_box, log_density[idx], -np.inf)

    return {"sample": sample, "log_q": log_q}
