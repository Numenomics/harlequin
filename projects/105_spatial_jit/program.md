# 105: Spatial Tracing-JIT Samplers with Reversible Deoptimization

You are researching **Spatial Tracing-JIT Samplers with Reversible Deoptimization** — running trajectories along a giant-step speculative fast path monitored by lightweight geometric guards (energy jump / curvature spike); when tripped, triggering a symmetric reversible deoptimization bailout to a tiny-step integrator while preserving exact detailed balance via forward–backward guard verification.

## Setup
- **Representation**: MCMC Stream (`harness_mcmc_stream.py` / `T2`)
- **Mutable file**: `spatial_jit.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `neals_funnel_10d`, `rosenbrock_10d`, `eight_schools`
  - Held-out: `neals_funnel_20d`, `horseshoe_regression`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess / grad_evals * 1000) - 0.5 * mean(swd)`
- **Hard Gate**:
  - Exact invariance (`gate_t2_exact_start_invariance` + `gate_asymptotic_exact` + `gate_tunable_stability`)
  - Zero NaNs/Infs, budget cap respected (`<= 150,000` evals), wall-clock time `< 25.0s`
- **Baseline**: Global fixed small-step HMC tuned to the stiffest region of the posterior.

## Research Directions
- Run a speculative giant-step leapfrog trajectory (`eps_fast ~ 0.15..0.30`) with a lightweight geometric guard (e.g., `|Delta H| > threshold` or `||grad||` / curvature spike).
- When the guard trips on the forward trajectory, bail out to a tiny-step symmetric integrator (`eps_safe = eps_fast / K`).
- Enforce **symmetric forward–backward guard verification**: after reaching `(q', p')`, check whether the reverse trajectory from `(q', -p')` would select the exact same integrator path (fast vs. deoptimized); if not, reject (`accept = False`) to guarantee exact detailed balance!
