# 10: Coupled MCMC & Coalescence (Unbiased Glynn-Rhee)

You are researching **Coupled MCMC** (Jacob, O'Leary, Atchadé 2020) to minimize meeting times `tau` while preserving exact T0 unbiasedness via Glynn-Rhee estimators.

## Setup
- **Representation**: Unbiased Coupled Replicates (`harness.py` / `T0`)
- **Mutable file**: `coupling.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `neals_funnel_10d`
  - Held-out: `student_t_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `-log1p(mean_tau) - 0.5 * mean(rmse)`
- **Hard Gate**:
  - `gate_t0_finite_unbiased` (marginal invariance / zero bias across replicates)
  - Finite meeting time `tau`, zero NaNs, wall-clock `< 20.0s`
- **Baseline**: Maximal reflection coupling for MALA with Glynn-Rhee unbiased estimator.

## Research Directions
- Implement coupled HMC (contractive + reflection coupling of momentum) or two-scale coupling to slash `tau` on curved/funnel targets.
- Tune lag `L`, `(k, m)` windowing, and preconditioned maximal reflection couplings without breaking exact unbiasedness.
