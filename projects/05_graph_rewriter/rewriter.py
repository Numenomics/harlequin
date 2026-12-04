"""Mutable solver for 05_graph_rewriter: Automatic Reparameterization & Bijections."""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp


def build_bijection(
    dim: int,
) -> tuple[
    Callable[[jnp.ndarray], jnp.ndarray],
    Callable[[jnp.ndarray], jnp.ndarray],
    Callable[[jnp.ndarray], jnp.ndarray],
]:
    """Return (forward_fn, inverse_fn, log_abs_det_jac_inv_fn) for coordinate rewriting.

    Baseline: Identity pass (no coordinate rewrite).
    """

    def forward_fn(theta: jnp.ndarray) -> jnp.ndarray:
        return theta

    def inverse_fn(z: jnp.ndarray) -> jnp.ndarray:
        return z

    def log_abs_det_jac_inv_fn(z: jnp.ndarray) -> jnp.ndarray:
        return jnp.array(0.0, dtype=jnp.float64)

    return forward_fn, inverse_fn, log_abs_det_jac_inv_fn
