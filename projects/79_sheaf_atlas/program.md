# Project 79: Sheaf Atlas (`sheaf_atlas.py`)

## Objective
Maximize `mean(ess/M) - 0.2 * mean(swd)` on curved ring and banana targets (`rosenbrock_10d`, `ring_4d`, etc.) using a tractable global density.

## Files
- **Mutable**: `sheaf_atlas.py` (`fit_and_sample_sheaf_atlas`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**: Exact normalized global `log_q`, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Multi-start L-BFGS-B + naive diagonal Laplace mixture importance sampling.
- **Directions**: Sheaf-glued local tangent-space charts (full/low-rank covariances aligned to manifold curvature), partition-of-unity chart weights, or local diffeomorphic chart warps with exact Jacobian determinants.
