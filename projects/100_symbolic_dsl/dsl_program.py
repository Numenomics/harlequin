"""[MUTABLE] Synthesized symbolic MCMC program for 100_symbolic_dsl.

Baseline: Standard velocity-Verlet leapfrog HMC encoded as a 5-primitive
program inside the measure-preserving DSL.
"""

from __future__ import annotations

import numpy as np

from dsl_runtime import (
    LeapfrogDrift,
    LeapfrogKick,
    MomentumRefresh,
    Primitive,
    Reflect,
    run_dsl_program,
)
from shared.gates import CountedTarget


def build_program(dim: int) -> list[Primitive]:
    """Return the synthesized symbolic MCMC program (list of DSL primitives)."""
    return [
        MomentumRefresh(alpha=0.0),
        LeapfrogKick(scale=0.5),
        LeapfrogDrift(scale=1.0),
        LeapfrogKick(scale=0.5),
        Reflect(flip_p=False),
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
    init_step = 0.20 / np.sqrt(max(dim, 1))
    return run_dsl_program(
        program=program,
        counted_target=counted_target,
        dim=dim,
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        n_integrator_steps=6,
        init_step_size=init_step,
        seed=seed,
    )
