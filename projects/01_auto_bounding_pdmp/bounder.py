"""[MUTABLE] Adaptive quintic-Hermite local Poisson rate upper-bounder.

The BPS rate along a ray is ``r(t) = -v . grad log p(theta + t v)``.  Each
probe is a single counted forward-over-reverse-over-reverse JVP through
``CountedTarget.grad_log_prob``: it costs one gradient evaluation in the
harness accounting and returns ``grad``, ``phi''`` and ``phi'''``, i.e. the
rate, its exact slope and its exact curvature at that point.

Two probes at the segment ends therefore pin ``(r, r', r'')`` at both ends and
define a quintic Hermite interpolant whose error is ``O(t_max**6)``.  The
returned ``(t_max, a, b)`` is the tightest affine majorant, anchored at
``(0, max(0, r(0)))``, of that interpolant over a fine grid, raised by a small
relative guard (a fraction of the bound's own peak) to absorb interpolation
error and roundoff.  Hence ``r(t) <= a + b t`` on ``[0, t_max]`` while the
bound hugs ``r`` instead of inflating it with a blanket Lipschitz constant.

Window sizing uses only local Taylor data:

* ``t_max ~ sqrt(scale / |r'(0)|)`` keeps the probe density proportional to
  the local variation rate (flat regions get long windows);
* ``t_max <= kappa * |r'(0)| / |r''(0)|`` keeps the second-order term small
  relative to the first-order term, which is what keeps the high-order
  interpolation error negligible on heavy-tailed geometries.

At a window end the next call begins at exactly the probed point with the same
velocity, so the exact end data is reused as the new start data (one probe per
such segment instead of two).  State is keyed by ``id(target)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

# Generic algorithmic constants (no target-specific values).
_T_MIN = 0.01
_T_MAX = 1.5
_T_SCALE = 6.0
_SLOPE_FLOOR = 0.05
_KAPPA = 1.2
_CURV_FLOOR = 1e-9
_REL_GUARD = 1e-2
_ABS_GUARD = 1e-9
_GRID = 64

_STATE: dict[int, dict] = {}

# Conditions H(0), H'(0), H''(0), H(1), H'(1), H''(1) for a quintic in s=t/T.
_COND = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        [0.0, 0.0, 2.0, 6.0, 12.0, 20.0],
    ],
    dtype=np.float64,
)
_COND_INV = np.linalg.inv(_COND)

_S = np.linspace(0.0, 1.0, _GRID + 2)[1:]


def _make_probe(target: CountedTarget):
    """Jitted (grad, phi'', phi''') at (x, v); one counted gradient evaluation."""

    def model(y, vv):
        grad, hv = jax.jvp(lambda w: target.grad_log_prob(w), (y,), (vv,))
        return grad, jnp.dot(vv, hv)

    def probe(x, vv):
        (grad, phi_pp), (_hv, phi_ppp) = jax.jvp(lambda y: model(y, vv), (x,), (vv,))
        return grad, phi_pp, phi_ppp

    return jax.jit(probe)


def _state_for(target: CountedTarget) -> dict:
    key = id(target)
    state = _STATE.get(key)
    if state is None:
        # Keeping a strong reference prevents id() reuse from aliasing state.
        state = {"target": target, "probe": _make_probe(target), "end": None}
        _STATE[key] = state
    return state


def _affine_majorant(
    t_max: float, r0: float, p0: float, q0: float, rT: float, pT: float, qT: float
) -> tuple[float, float]:
    """Tightest ``a + b t`` anchored at ``(0, max(0, r0))`` above the quintic."""
    rhs = np.array([r0, p0 * t_max, q0 * t_max * t_max,
                    rT, pT * t_max, qT * t_max * t_max])
    coef = _COND_INV @ rhs

    h = np.zeros_like(_S)
    for c in coef[::-1]:
        h = h * _S + c

    a = max(0.0, r0)
    b = float(np.max((h - a) / (_S * t_max)))

    # Guard relative to the bound's own peak: interpolation error peaks in the
    # interior, not at the ends, so endpoint magnitudes are the wrong scale.
    scale = max(1.0, abs(r0), abs(rT), a + b * t_max)
    guard = _REL_GUARD * scale + _ABS_GUARD
    a += guard
    b = max(b + guard / t_max, -a / t_max)  # keep a + b*t_max >= 0
    return a, b


def propose_bound(
    target: CountedTarget,
    theta: np.ndarray,
    v: np.ndarray,
    grad_theta: np.ndarray,
) -> tuple[float, float, float]:
    """Propose ``(t_max, a, b)`` with ``r(t) <= a + b * t`` on ``[0, t_max]``."""
    theta = np.asarray(theta, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    grad_theta = np.asarray(grad_theta, dtype=np.float64)

    state = _state_for(target)
    probe = state["probe"]

    r0 = float(-np.dot(v, grad_theta))

    # Reuse exact end data when continuing from the probed point in the same
    # direction (window end); otherwise probe the local Taylor data at theta.
    end = state["end"]
    p0 = q0 = None
    if end is not None and np.array_equal(v, end[1]) and np.array_equal(theta, end[0]):
        p0, q0 = end[2], end[3]
    if p0 is None:
        _g0, phi_pp0, phi_ppp0 = probe(jnp.asarray(theta), jnp.asarray(v))
        p0 = -float(phi_pp0)
        q0 = -float(phi_ppp0)

    # Window length from local variation rate, capped by relative curvature.
    t_max = np.sqrt(_T_SCALE / (abs(p0) + _SLOPE_FLOOR))
    if abs(q0) > _CURV_FLOOR:
        t_max = min(t_max, _KAPPA * (abs(p0) + _SLOPE_FLOOR) / abs(q0))
    t_max = float(np.clip(t_max, _T_MIN, _T_MAX))

    x_end = theta + t_max * v
    g_end, phi_ppT, phi_pppT = probe(jnp.asarray(x_end), jnp.asarray(v))
    rT = float(-np.dot(v, np.asarray(g_end)))
    pT = -float(phi_ppT)
    qT = -float(phi_pppT)
    state["end"] = (x_end, v.copy(), pT, qT)

    a, b = _affine_majorant(t_max, r0, p0, q0, rT, pT, qT)
    return t_max, a, b
