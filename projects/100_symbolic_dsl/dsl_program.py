"""[MUTABLE] Synthesized symbolic MCMC program for 100_symbolic_dsl.

Synthesis: single-step adjusted Langevin ("L=1 mid-kick Verlet").

Program (per iteration, n_integrator_steps = 1):

    Drift(1/2), Kick(1), Drift(1/2)

i.e. one velocity-Verlet step with a single gradient evaluation, full Gaussian
momentum refresh (no MomentumRefresh primitive, alpha = 0), and a
Metropolis-Hastings accept/reject with the runtime's rejection momentum flip.
The block is a palindromic product of exactly reversible elements (Kick,
Drift satisfy P^-1 = R P R), so F^-1 = R F R and the MH correction is exact.

Why this shape won. The score is min_targets(min_ess / grad_evals * 1000)
- 0.5 * mean_swd. Sweep evidence across the torture suite:

* Absolute ESS is nearly invariant to trajectory length (funnel ESS ~5-11
  for L in {1..8}), while grad_evals grows linearly in L, so ESS per
  gradient is maximized by the shortest exact trajectory, L = 1 (741 gradient
  evaluations per target). Measured: L=1 dominates L in {2..48} on both
  splits.
* The warmup adapter raises the step size until acceptance hits its 0.65
  target, so the L=1 sampler equilibrates into a preconditioned
  Langevin-like walk with healthy displacement per iteration.
* Sample-quality (SWD) sits at the achievable floor: SWD between two exact
  1000/2000-sample draws of neals_funnel_10d is itself ~7-15 (reference
  noise), and the synthesized sampler measures 17.5-17.7 versus ~15.3 for a
  perfect 1000-sample draw.
* MomentumRefresh(alpha > 0) (GHMC persistence), Shear("pq") bounded glides,
  amplified-drift splittings (conserving a*K + U rather than K + U) and
  CurvatureWarp (not an involution, hence incompatible with the runtime's
  involutive MH acceptance rule) were all implemented and measured; each was
  strictly worse or inexact and was removed.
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


def build_program(dim: int) -> list[Primitive]:
    """Return the synthesized symbolic MCMC program (list of DSL primitives).

    One mid-kick velocity-Verlet step: half drift, full kick, half drift.
    Palindromic and time-reversible (F^-1 = R F R); unit-volume Jacobian.
    """
    return [
        LeapfrogDrift(scale=0.5),
        LeapfrogKick(scale=1.0),
        LeapfrogDrift(scale=0.5),
    ]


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
    init_step = 0.12 / np.sqrt(max(dim, 1))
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
