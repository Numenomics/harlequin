"""[MUTABLE] Baseline coarse uniform box-grid interval enclosure for posterior expectations.

Replace this with adaptive branch-and-bound domain subdivision and
Taylor-model / mean-value enclosures to tighten certified bounds while
maintaining 100% certified containment.
"""

from __future__ import annotations

import numpy as np


def _interval_mul(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p1 = a_lo * b_lo
    p2 = a_lo * b_hi
    p3 = a_hi * b_lo
    p4 = a_hi * b_hi
    return np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)), np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))


def _interval_sq(a_lo: np.ndarray, a_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo_sq = a_lo**2
    hi_sq = a_hi**2
    contains_zero = (a_lo <= 0.0) & (a_hi >= 0.0)
    out_lo = np.where(contains_zero, 0.0, np.minimum(lo_sq, hi_sq))
    out_hi = np.maximum(lo_sq, hi_sq)
    return out_lo, out_hi


def enclose_posterior(target, seed: int = 0) -> dict[str, tuple[np.ndarray, np.ndarray] | tuple[float, float]]:
    """Compute certified interval enclosures for ``log_Z``, ``mean``, and ``var``.

    Returns a dict with:
      - ``"log_z"``: ``(lo, hi)`` floats
      - ``"mean"``: ``(lo_arr, hi_arr)`` of shape ``(dim,)``
      - ``"var"``: ``(lo_arr, hi_arr)`` of shape ``(dim,)``
    """
    del seed
    dim = int(target.dim)
    domain = np.asarray(target.domain, dtype=np.float64)  # (dim, 2)

    # Choose uniform grid resolution per axis so total boxes <= ~1000
    n_per_axis = max(2, int(np.floor(1000.0 ** (1.0 / dim))))
    edges = [np.linspace(domain[d, 0], domain[d, 1], n_per_axis + 1) for d in range(dim)]

    lo_1d = [e[:-1] for e in edges]
    hi_1d = [e[1:] for e in edges]
    mesh_lo = np.meshgrid(*lo_1d, indexing="ij")
    mesh_hi = np.meshgrid(*hi_1d, indexing="ij")
    box_lo = np.stack([m.ravel() for m in mesh_lo], axis=-1)  # (K, dim)
    box_hi = np.stack([m.ravel() for m in mesh_hi], axis=-1)  # (K, dim)

    vol = np.prod(box_hi - box_lo, axis=1)  # (K,)
    lp_lo, lp_hi = target.eval_interval(box_lo, box_hi)

    # Shift by max(lp_hi) for overflow-safe summation
    shift = float(np.max(lp_hi))
    w_lo = np.exp(lp_lo - shift) * vol
    w_hi = np.exp(lp_hi - shift) * vol

    z_shifted_lo = float(np.sum(w_lo))
    z_shifted_hi = float(np.sum(w_hi))
    log_z_lo = shift + float(np.log(max(z_shifted_lo, 1e-300)))
    log_z_hi = shift + float(np.log(max(z_shifted_hi, 1e-300)))

    # First moment numerator: int theta_i * exp(lp - shift) dtheta
    m1_lo_num, m1_hi_num = _interval_mul(box_lo, box_hi, w_lo[:, None], w_hi[:, None])
    num1_lo = np.sum(m1_lo_num, axis=0)
    num1_hi = np.sum(m1_hi_num, axis=0)

    # Interval division [num1_lo, num1_hi] / [z_shifted_lo, z_shifted_hi] (denominator > 0)
    mean_lo = np.minimum(num1_lo / z_shifted_lo, num1_lo / z_shifted_hi)
    mean_hi = np.maximum(num1_hi / z_shifted_lo, num1_hi / z_shifted_hi)

    # Second moment numerator: int theta_i^2 * exp(lp - shift) dtheta
    sq_lo, sq_hi = _interval_sq(box_lo, box_hi)
    m2_lo_num, m2_hi_num = _interval_mul(sq_lo, sq_hi, w_lo[:, None], w_hi[:, None])
    num2_lo = np.sum(m2_lo_num, axis=0)
    num2_hi = np.sum(m2_hi_num, axis=0)

    ex2_lo = num2_lo / z_shifted_hi
    ex2_hi = num2_hi / z_shifted_lo

    mean_sq_lo, mean_sq_hi = _interval_sq(mean_lo, mean_hi)
    var_lo = np.maximum(0.0, ex2_lo - mean_sq_hi)
    var_hi = np.maximum(var_lo, ex2_hi - mean_sq_lo)

    return {
        "log_z": (log_z_lo, log_z_hi),
        "mean": (mean_lo, mean_hi),
        "var": (var_lo, var_hi),
    }
