# 03: Unadjusted & Splitting Langevin Integrators

You are researching **Unadjusted Langevin / Underdamped / Splitting Integrators** (BAOAB, OBABO, UBU, SGNHT, etc.) in the ultra-low-gradient-budget regime (`<= 2,000` gradient evaluations).

## Setup
- **Representation**: MCMC Stream (`harness.py` / `T3`)
- **Mutable file**: `integrator.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `eight_schools`, `german_credit`
  - Held-out: `student_t_10d`, `hier_logistic`

## Metric & Gates
- **Primary Metric** (higher is better): `-mean(swd)` at `step_size_scale=1.0`
- **Hard Gate**:
  - Stability across step-size perturbations (`0.8x`, `1.0x`, `1.2x`), zero NaNs/Infs
  - Strictly `<= 2,000` gradient evaluations per target run, wall-clock `< 20.0s`
- **Baseline**: Unadjusted Langevin Algorithm (ULA) with 4 chains x 400 steps (1,600 grad evals).

## Research Directions
- Implement underdamped Langevin splitting schemes (BAOAB / OBABO / UBU) for 2nd-order weak accuracy and lower discretization bias.
- Add adaptive step-size scheduling or randomized step-size / SAGA-style variance reduction within the 2,000-eval cap.
