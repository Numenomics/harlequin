# 05: Automatic Coordinate Rewriting for HMC

You are researching **Automatic Bijective Reparameterizations** (non-centered / affine / normalizing-flow coordinate rewrites) that precondition funnel and hierarchical posteriors for a fixed, unadapted vanilla HMC sampler.

## Setup
- **Representation**: MCMC Stream (`harness.py` / `T2`)
- **Mutable file**: `rewriter.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `neals_funnel_10d`, `eight_schools`
  - Held-out: `neals_funnel_20d`, `hier_logistic`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess / wall_sec)` of the fixed HMC baseline
- **Hard Gate**:
  - Exact change-of-variables log-density equivalence (`|log p_orig(theta) - (log p_new(z) + log|det J|)| < 1e-6`)
  - Exact invertibility (`||inverse(forward(theta)) - theta|| < 1e-7`)
  - Zero NaNs/Infs, wall-clock `< 20.0s`
- **Baseline**: Identity pass (`z = theta`, `log|det J| = 0`).

## Research Directions
- Implement exact analytical non-centering / funnel-decoupling bijections (`theta[1:] = exp(0.5 * z[0]) * z[1:]`) with closed-form Jacobian log-determinants.
- Extend to learned or adaptive affine/triangular/RealNVP bijections with exact `slogdet` or triangular Jacobian determinants.
