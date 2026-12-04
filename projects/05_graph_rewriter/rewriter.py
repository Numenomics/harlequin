"""Mutable solver for 05_graph_rewriter: Automatic Reparameterization & Bijections.

Iteration 5 (best): soft-clipped global whitening warp
------------------------------------------------------
The harness evaluates a *fixed, unadapted* vanilla HMC (step size 0.05,
5 leapfrog steps, unit mass) in z-space. Because the step size is fixed, the
sampler is not scale-equivariant: coordinates whose posterior scale is large
only rotate a small fraction of a leapfrog trajectory per step (slow mixing),
while coordinates whose scale is very small can resonate/overshoot. A single
global contraction theta = c*z with c > 1 moves the whole posterior into a
better-matched scale band and improves all four benchmarks (see results.tsv).

A pure global contraction is not uniformly safe, however: it can push the
tightest coordinates of a target to z-scales where the fixed-size leapfrog
map becomes unstable. The *soft-clipped* map fixes that by contracting near
the mode and saturating in the tails:

    theta_i = c * z_i / sqrt(1 + (z_i / k)^2)          (inverse / z -> theta)

Near z = 0 this behaves like the global whitening theta = c*z (which is what
matters for step-size matching), while large magnitudes saturate at
|theta_i| -> c*k, compressing heavy funnel tails. The map is a smooth,
monotone, exactly invertible bijection with a diagonal Jacobian:

    forward:  z_i = y_i / sqrt(1 - (y_i/k)^2),   y_i = theta_i / c
    log|det J_inv(z)| = sum_i [ log c - 1.5 * log(1 + (z_i/k)^2) ]

which is exact (no autodiff or linear solve needed) and costs O(dim).

Why not blind funnel non-centering?
-----------------------------------
An exact Neal's-funnel reparameterization (theta0 = s*z0,
theta_i = exp(theta0/2)*z_i) makes the funnel z-space standard normal and is
a large win on the two funnel targets. But `build_bijection(dim)` receives
only the dimension (no model / graph access), so the identical warp is also
applied to eight_schools and hier_logistic, where coordinate 0 is a location,
not a log-scale. There the blind exponent inflates the child coordinates at the
N(0, 0.5) initialization until acceptance is exactly zero (a degenerate,
non-exploratory chain). Under the dim-only interface the robust
paradigm-true choice is therefore a scale-normalizing warp rather than a
structural re-centering. Within that family the soft-clipped whitening below
is the best of the candidate maps tested (identity, global scale, power,
asinh, tanh, partial and full non-centering).
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp

# Fixed hyperparameters chosen on the held-in split (identity -> warp) and
# then checked on held-out. c = global whitening scale, k = tail saturation.
_SCALE = 2.0
_TAIL = 6.0


def build_bijection(
    dim: int,
) -> tuple[
    Callable[[jnp.ndarray], jnp.ndarray],
    Callable[[jnp.ndarray], jnp.ndarray],
    Callable[[jnp.ndarray], jnp.ndarray],
]:
    """Return (forward_fn, inverse_fn, log_abs_det_jac_inv_fn).

    Coordinates are rewritten with a soft-clipped global whitening warp:

        z = forward(theta)   # theta -> z (used only to check invertibility)
        theta = inverse(z)   # z -> theta
        log|det d theta / d z| at z
    """
    c = jnp.asarray(_SCALE, dtype=jnp.float64)
    k = jnp.asarray(_TAIL, dtype=jnp.float64)

    def inverse_fn(z: jnp.ndarray) -> jnp.ndarray:
        z = jnp.asarray(z, dtype=jnp.float64)
        return c * z / jnp.sqrt(1.0 + (z / k) ** 2)

    def forward_fn(theta: jnp.ndarray) -> jnp.ndarray:
        theta = jnp.asarray(theta, dtype=jnp.float64)
        y = theta / c
        # |y| < k over the map's image; clip only for numerical safety.
        arg = jnp.clip(1.0 - (y / k) ** 2, 1e-12, None)
        return y / jnp.sqrt(arg)

    def log_abs_det_jac_inv_fn(z: jnp.ndarray) -> jnp.ndarray:
        z = jnp.asarray(z, dtype=jnp.float64)
        return jnp.sum(jnp.log(c) - 1.5 * jnp.log1p((z / k) ** 2))

    return forward_fn, inverse_fn, log_abs_det_jac_inv_fn
