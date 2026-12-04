"""[MUTABLE] Local Poisson rate upper-bounder for 01_auto_bounding_pdmp.

Baseline: Conservative fixed-window Lipschitz upper bounder for the Bouncy
Particle Sampler (BPS) rate lambda(t) = max(0, -v . grad log p(theta + t v)).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget

T_WINDOW = 0.04


def propose_bound(
    target: CountedTarget,
    theta: np.ndarray,
    v: np.ndarray,
    grad_theta: np.ndarray,
) -> tuple[float, float, float]:
    """Propose ``(t_max, a, b)`` such that ``lambda(t) <= a + b * t`` on ``[0, t_max]``.

    Args:
        target: ``CountedTarget`` providing ``log_prob`` and ``grad_log_prob``.
        theta: Current position of shape ``(dim,)``.
        v: Current velocity of shape ``(dim,)``.
        grad_theta: ``grad_log_prob(theta)`` of shape ``(dim,)``.
    """
    t_max = T_WINDOW
    lam0 = max(0.0, float(-np.dot(v, grad_theta)))

    grad_end = np.asarray(
        target.grad_log_prob(jnp.asarray(theta + t_max * v, dtype=jnp.float64)),
        dtype=np.float64,
    )
    v_norm = float(np.linalg.norm(v))
    dg_norm = float(np.linalg.norm(grad_end - grad_theta))
    lip_rate = v_norm * (dg_norm / t_max)

    # Conservative safety factor so lambda(t) <= a + b*t holds across [0, t_max]
    a = lam0 + 0.1 + 0.5 * t_max * lip_rate
    b = 3.0 * lip_rate
    return t_max, a, b
