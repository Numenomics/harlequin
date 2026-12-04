# 100: Automated Conjecture-and-Proof MCMC Synthesis (Symbolic Measure-Preserving DSL)

You are researching **Symbolic Measure-Preserving MCMC Synthesis** — composing elementary measure-preserving primitives (`Shear`, `Scale`, `Reflect`, `LeapfrogKick`, `LeapfrogDrift`, `MomentumRefresh`, `CurvatureWarp`) from `dsl_runtime.py` into a synthesized MCMC program in `dsl_program.py` evaluated across a torture suite (funnels, mixtures, stiff Gaussians, heavy tails).

## Setup
- **Representation**: MCMC Stream (`T2` exact-balance DSL)
- **Mutable file**: `dsl_program.py`
- **Immutable files**: `dsl_runtime.py`, `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `neals_funnel_10d`, `gmm_4mode_10d`, `ill_cond_gaussian_100d`
  - Held-out: `neals_funnel_20d`, `student_t_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `min_over_targets(min_ess / grad_evals * 1000) - 0.5 * mean(swd)` (maximizes worst-case min-ESS across the torture suite).
- **Hard Gate**:
  - Automated Jacobian verification (`verify_program_jacobians`) on every deterministic primitive
  - Exact start invariance (`gate_t2_exact_start_invariance`)
  - Zero NaNs, budget cap (`<= 120,000` evals), wall-clock time `< 25.0s`
- **Baseline**: Standard velocity-Verlet leapfrog HMC encoded as a 5-primitive program inside the DSL.

## Research Directions
- **Higher-Order / Symmetric Split Composition**: Compose `LeapfrogKick`, `LeapfrogDrift`, `Shear`, `Scale`, and `CurvatureWarp` into symmetric palindromic integrators (e.g., McLachlan / Yoshida / Omelyan splittings).
- **Persistent Momentum + Nonlinear Shears**: Use `MomentumRefresh(alpha > 0)` (L2MC / GHMC) paired with `Shear` and `CurvatureWarp` to traverse funnels and heavy tails without losing energy conservation.
- **Dimension-Aware Program Synthesis**: Synthesize `build_program(dim)` conditioned on `dim` to adaptively balance step-size, warp strength, and momentum persistence.
