# Project 68: Ricci Flatten (`ricci_flatten.py`)

## Objective
Maximize `mean(min_ess_per_1k) - 0.5 * mean(swd)` on funnels and curved ridges (`neals_funnel_10d`, `rosenbrock_10d`, `neals_funnel_20d`).

## Files
- **Mutable**: `ricci_flatten.py` (`sample_ricci_flatten`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(min_ess_per_1k) - 0.5 * mean(swd)`
- **Hard Gate**: Exact change-of-variables Jacobian + MH detailed balance, zero NaNs, T2 bounded SWD & moment error, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Diagonal-preconditioned Euclidean HMC.
- **Ideas**: Ricci-curvature flattening diffeomorphisms (`theta = phi(z)` with exact `log_det_J`), non-centered / radial-exponential funnel warps, or learned triangular/spline transport + HMC.
