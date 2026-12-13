"""[IMMUTABLE] Symbolic measure-preserving MCMC DSL runtime for 100_symbolic_dsl.

Exposes elementary measure-preserving primitives:
  - Shear
  - Scale
  - Reflect
  - LeapfrogKick
  - LeapfrogDrift
  - MomentumRefresh
  - CurvatureWarp

Includes automated Jacobian log-determinant verification and JIT-compiled
Metropolis-Hastings trajectory execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Union

import jax
import jax.numpy as jnp
import numpy as np

from shared.gates import CountedTarget


@dataclass(frozen=True)
class MomentumRefresh:
    """Partial or full Gaussian momentum refresh: p' = alpha * p + sqrt(1 - alpha^2) * eps."""

    alpha: float = 0.0


@dataclass(frozen=True)
class LeapfrogKick:
    """Symplectic momentum kick: p' = p + scale * eps * grad_log_p(q)."""

    scale: float = 0.5


@dataclass(frozen=True)
class LeapfrogDrift:
    """Symplectic position drift: q' = q + scale * eps * p."""

    scale: float = 1.0


@dataclass(frozen=True)
class Shear:
    """Volume-preserving nonlinear shear between q and p."""

    axis: str = "qp"  # "qp" updates p from tanh(q); "pq" updates q from tanh(p)
    strength: float = 0.05


@dataclass(frozen=True)
class Scale:
    """Symplectic diagonal scaling: q' = exp(s)*q, p' = exp(-s)*p."""

    log_scale: float = 0.0


@dataclass(frozen=True)
class Reflect:
    """Sign reflection on momentum (or no-op if flip_p=False)."""

    flip_p: bool = False


@dataclass(frozen=True)
class CurvatureWarp:
    """Diagonal diffeomorphism on q with exact analytical Jacobian:
    q' = q + strength * sin(q) * exp(-0.1 * sum(p^2) / D).
    Note: |strength| < 0.9 guarantees strict monotonicity / bijectivity.
    """

    strength: float = 0.0


Primitive = Union[
    MomentumRefresh,
    LeapfrogKick,
    LeapfrogDrift,
    Shear,
    Scale,
    Reflect,
    CurvatureWarp,
]


def apply_deterministic_primitive(
    prim: Primitive,
    q: jax.Array,
    p: jax.Array,
    grad_fn: Callable[[jax.Array], jax.Array],
    step_size: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply a deterministic DSL primitive and return (q_new, p_new, log_det_jac)."""
    zero = jnp.array(0.0, dtype=jnp.float64)

    if isinstance(prim, LeapfrogKick):
        g = jnp.clip(grad_fn(q), -500.0, 500.0)
        return q, p + (prim.scale * step_size) * g, zero

    if isinstance(prim, LeapfrogDrift):
        return q + (prim.scale * step_size) * p, p, zero

    if isinstance(prim, Shear):
        if prim.axis == "qp":
            return q, p + prim.strength * jnp.tanh(q), zero
        if prim.axis == "pq":
            return q + prim.strength * jnp.tanh(p), p, zero
        raise ValueError(f"Unknown Shear axis: {prim.axis}")

    if isinstance(prim, Scale):
        s = jnp.clip(prim.log_scale, -2.0, 2.0)
        return q * jnp.exp(s), p * jnp.exp(-s), zero

    if isinstance(prim, Reflect):
        return (q, -p, zero) if prim.flip_p else (q, p, zero)

    if isinstance(prim, CurvatureWarp):
        w = float(np.clip(prim.strength, -0.85, 0.85))
        gate = jnp.exp(-0.1 * jnp.mean(p**2))
        q_new = q + w * gate * jnp.sin(q)
        # Diagonal Jacobian dq_new_i / dq_i = 1 + w * gate * cos(q_i)
        log_det = jnp.sum(jnp.log(jnp.abs(1.0 + w * gate * jnp.cos(q))))
        return q_new, p, log_det

    raise TypeError(f"Unsupported deterministic primitive: {type(prim)}")


def verify_program_jacobians(
    program: Sequence[Primitive],
    dim: int,
    grad_fn: Callable[[jax.Array], jax.Array],
    step_size: float,
    seed: int = 0,
    atol: float = 1e-4,
) -> bool:
    """Automatically verify declared log|det J| and involutive reversibility.

    Checks:
      1. Every MomentumRefresh has 0 <= alpha < 1.
      2. Every deterministic primitive's declared log|det J| matches autodiff slogdet(J).
      3. The composed deterministic block T(q, p) -> (q', p', ld) has matching
         composed log|det J_T| and satisfies exact momentum-flip involutive
         reversibility: T(flip(T(q, p))) == flip(q, p) and ld_fwd + ld_rev == 0,
         where flip(q, p) = (q, -p).
    """
    rng = np.random.default_rng(seed)
    q0 = jnp.asarray(rng.normal(0.0, 0.7, size=dim))
    p0 = jnp.asarray(rng.normal(0.0, 0.7, size=dim))
    z0 = jnp.concatenate([q0, p0])

    det_prims: list[Primitive] = []
    for prim in program:
        if isinstance(prim, MomentumRefresh):
            if not (0.0 <= prim.alpha < 1.0):
                return False
            continue
        det_prims.append(prim)

        def _map_z(z: jax.Array, pr: Primitive = prim) -> jax.Array:
            q_in, p_in = z[:dim], z[dim:]
            q_out, p_out, _ = apply_deterministic_primitive(pr, q_in, p_in, grad_fn, step_size)
            return jnp.concatenate([q_out, p_out])

        _, _, declared_ld = apply_deterministic_primitive(prim, q0, p0, grad_fn, step_size)
        jac = jax.jacobian(_map_z)(z0)
        _, autodiff_ld = jnp.linalg.slogdet(jac)
        if not np.isfinite(float(declared_ld)) or not np.isfinite(float(autodiff_ld)):
            return False
        if abs(float(declared_ld) - float(autodiff_ld)) > atol:
            return False

    if not det_prims:
        return False

    def _composed(q_in: jax.Array, p_in: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        qc, pc = q_in, p_in
        ld_tot = jnp.array(0.0, dtype=jnp.float64)
        for pr in det_prims:
            qc, pc, ld = apply_deterministic_primitive(pr, qc, pc, grad_fn, step_size)
            ld_tot = ld_tot + ld
        return qc, pc, ld_tot

    def _composed_z(z: jax.Array) -> jax.Array:
        qo, po, _ = _composed(z[:dim], z[dim:])
        return jnp.concatenate([qo, po])

    # Composed Jacobian check
    q1, p1, ld1 = _composed(q0, p0)
    jac_c = jax.jacobian(_composed_z)(z0)
    _, autodiff_ld_c = jnp.linalg.slogdet(jac_c)
    if not np.isfinite(float(ld1)) or not np.isfinite(float(autodiff_ld_c)):
        return False
    if abs(float(ld1) - float(autodiff_ld_c)) > atol:
        return False

    # Momentum-flip involutive reversibility check: T(flip(T(z0))) == flip(z0)
    q2, p2, ld2 = _composed(q1, -p1)
    if not (np.all(np.isfinite(q2)) and np.all(np.isfinite(p2)) and np.isfinite(float(ld2))):
        return False
    q_err = float(jnp.max(jnp.abs(q2 - q0)))
    p_err = float(jnp.max(jnp.abs((-p2) - p0)))
    ld_err = abs(float(ld1) + float(ld2))
    if q_err > atol or p_err > atol or ld_err > atol:
        return False

    return True


def run_dsl_program(
    program: Sequence[Primitive],
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 120,
    n_samples: int = 250,
    n_integrator_steps: int = 6,
    init_step_size: float = 0.15,
    seed: int = 0,
) -> np.ndarray:
    """Execute a symbolic MCMC DSL program across n_chains with MH correction."""
    rng = np.random.default_rng(seed)
    vg_batch = jax.jit(jax.vmap(counted_target.value_and_grad))
    grad_single = lambda x: counted_target.value_and_grad(x)[1]

    # Separate MomentumRefresh primitives (applied at start of each iteration)
    # from the deterministic integrator block (repeated n_integrator_steps times).
    refresh_prims = [pr for pr in program if isinstance(pr, MomentumRefresh)]
    det_prims = [pr for pr in program if not isinstance(pr, MomentumRefresh)]
    alpha_refresh = refresh_prims[0].alpha if refresh_prims else 0.0
    beta_refresh = float(np.sqrt(max(0.0, 1.0 - alpha_refresh**2)))

    q = rng.normal(0.0, 1.0, size=(n_chains, dim))
    # Displace the second half of chains so start-invariance gates test distinct basins
    if n_chains >= 2:
        q[n_chains // 2 :] += 1.5
    p = rng.standard_normal((n_chains, dim))
    lp_j, _ = vg_batch(jnp.asarray(q))
    lp = np.asarray(lp_j, dtype=np.float64)

    step_size = float(init_step_size)

    def _step_block(q_in: jax.Array, p_in: jax.Array, eps: float) -> tuple[jax.Array, jax.Array, jax.Array]:
        qc, pc = q_in, p_in
        ld_tot = jnp.array(0.0, dtype=jnp.float64)
        for pr in det_prims:
            qc, pc, ld = apply_deterministic_primitive(pr, qc, pc, grad_single, eps)
            ld_tot = ld_tot + ld
        return qc, pc, ld_tot

    step_block_batch = jax.jit(jax.vmap(_step_block, in_axes=(0, 0, None)))

    total_iters = n_warmup + n_samples
    chains = np.empty((n_chains, n_samples, dim), dtype=np.float64)

    for it in range(total_iters):
        p = alpha_refresh * p + beta_refresh * rng.standard_normal((n_chains, dim))
        q_cur = jnp.asarray(q)
        p_cur = jnp.asarray(p)
        ld_accum = np.zeros(n_chains, dtype=np.float64)

        for _ in range(n_integrator_steps):
            q_cur, p_cur, ld_j = step_block_batch(q_cur, p_cur, step_size)
            ld_accum += np.asarray(ld_j, dtype=np.float64)

        q_prop = np.asarray(q_cur, dtype=np.float64)
        p_prop = np.asarray(p_cur, dtype=np.float64)
        lp_prop_j, _ = vg_batch(jnp.asarray(q_prop))
        lp_prop = np.asarray(lp_prop_j, dtype=np.float64)

        h_cur = -lp + 0.5 * np.sum(p**2, axis=1)
        h_prop = -lp_prop + 0.5 * np.sum(p_prop**2, axis=1)
        log_alpha = h_cur - h_prop + ld_accum
        finite_ok = np.isfinite(lp_prop) & np.all(np.isfinite(q_prop), axis=1)
        acc = finite_ok & (np.log(rng.uniform(size=n_chains)) < log_alpha)

        q = np.where(acc[:, None], q_prop, q)
        p = np.where(acc[:, None], p_prop, -p)
        lp = np.where(acc, lp_prop, lp)

        if it < n_warmup:
            acc_rate = float(np.mean(acc))
            step_size *= float(np.exp(0.1 * (acc_rate - 0.65)))
            step_size = float(np.clip(step_size, 1e-3, 1.5))
        else:
            chains[:, it - n_warmup, :] = q

    return chains
