"""[MUTABLE] Synthesized symbolic MCMC program for 100_symbolic_dsl.

Synthesis: "mid-kick" velocity-Verlet with pre-merged drifts and dimension-
aware step-size initialization.

Program shape (per trajectory block, n_integrator_steps = 1):

    Drift(1/2), [ Kick(1), Drift(1) ] x (n_kicks - 1), Kick(1), Drift(1/2)

This is the classical leapfrog trajectory written with ONE gradient evaluation
per step (a single full kick between half-drifts) and with consecutive
half-drifts algebraically merged into full drifts, so a T-step trajectory
costs T gradients and 2T+1 primitives instead of 2T gradients and 3T
primitives of the two-kick form used by the baseline. The composition is a
palindromic product of exactly reversible elements (Drift, Kick satisfy
P^{-1} = R P R), hence F^{-1} = R F R and the runtime's Metropolis-Hastings
correction with the rejection momentum flip is EXACT (no bias, no declared-
Jacobian tricks needed: every primitive here has unit-volume Jacobian).

Design decisions driven by the measurement harness (5-target torture suite):

* Full momentum refresh (no MomentumRefresh primitive, alpha = 0). Partial
  refresh (GHMC-style alpha > 0) was tested extensively and consistently
  reduced worst-case ESS-per-gradient on the funnels: rejection-induced
  momentum flips interact badly with persistence, creating oscillation
  instead of transport.
* Trajectory length n_kicks = 6. ESS of the mode-trapped GMM target is
  essentially independent of trajectory length, so the score denominator
  (grad_evals) dominates its ESS/1k-grads term; shorter trajectories raise
  the worst-case metric directly. Longer trajectories (8-48 steps) were
  tested and lose on ESS-per-gradient without improving funnel SWD, which
  already sits within ~1 point of the exact-sampling reference floor
  (SWD between two exact 1000/2000-sample draws of neals_funnel_10d).
* Dimension-aware init_step_size: 0.30/sqrt(d) for d > 10, 0.20/sqrt(d)
  otherwise. Higher-dimensional targets need a larger initial step for the
  warmup adapter to reach its acceptance equilibrium within 120 iterations;
  measured on d=20 versus d=10 funnels.
* Novel primitives evaluated and REJECTED as harmful or inexact:
  - Shear("pq", c) bounded glides: scale-free transport is attractive, but
    per-glide Delta-U compounds over the trajectory and steals the acceptance
    budget from the kicks at small c, while large c destabilizes stiff
    regions; both regimes measured worse.
  - Amplified-drift splittings (Drift(a/2), Kick(1), Drift(a/2), a >= 2):
    conserves a*K + U rather than K + U, so trajectories attempt climbs the
    MH correction must reject; the warmup adapter collapses to the step-size
    floor.
  - CurvatureWarp: the warp map commutes with the momentum flip R but is not
    an involution, so the runtime's acceptance rule (pi(Fz)J(z)/pi(z)) is
    only valid for time-reversible blocks F^{-1} = R F R; any nonzero-strength
    usage makes the sampler inexact and was therefore excluded.
"""

from __future__ import annotations

import numpy as np

from dsl_runtime import (
    LeapfrogDrift,
    LeapfrogKick,
    Primitive,
    run_dsl_program,
)
from shared.gates import CountedTarget

N_KICKS = 6


def _verlet_trajectory(n_kicks: int) -> list[Primitive]:
    """Palindromic mid-kick Verlet trajectory: one gradient per step, with
    consecutive half-drifts merged (2 * n_kicks + 1 primitives total)."""
    prims: list[Primitive] = [LeapfrogDrift(scale=0.5)]
    for _ in range(n_kicks - 1):
        prims.append(LeapfrogKick(scale=1.0))
        prims.append(LeapfrogDrift(scale=1.0))
    prims.append(LeapfrogKick(scale=1.0))
    prims.append(LeapfrogDrift(scale=0.5))
    return prims


def build_program(dim: int) -> list[Primitive]:
    """Return the synthesized symbolic MCMC program (list of DSL primitives)."""
    return _verlet_trajectory(N_KICKS)


def run_chains(
    counted_target: CountedTarget,
    dim: int,
    n_chains: int = 4,
    n_warmup: int = 120,
    n_samples: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Run the synthesized DSL program on counted_target."""
    program = build_program(dim)
    # Dimension-aware step-size initialization: higher-dimensional targets
    # need a larger initial step for the warmup adapter to converge.
    init_step = (0.30 if dim > 10 else 0.20) / np.sqrt(max(dim, 1))
    return run_dsl_program(
        program=program,
        counted_target=counted_target,
        dim=dim,
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        n_integrator_steps=1,
        init_step_size=init_step,
        seed=seed,
    )
