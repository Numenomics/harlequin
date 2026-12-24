# Project 57: Picard-Lefschetz Thimble Sampling (`thimble_sampler.py`)

## Objective
Maximize phase effective sample size while minimizing relative integral error (`mean(phase_ess) - 2.0 * mean(rel_err)`) on oscillatory complex-action integrals `Z = int exp(-S(x)) dx`.

## Files
- **Mutable**: `thimble_sampler.py` (`sample_thimble`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(phase_ess) - 2.0 * mean(rel_err)`
- **Hard Gate**: Unbiased complex-reweighted integral estimate (`rel_err <= 0.5`), valid `phase_ess`, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard real-space Gaussian Importance Sampling.
- **Ideas**: Holomorphic gradient-flow Lefschetz thimble deformation, complex saddle-point contour shift, or neural/spline complex contour integration with exact complex Jacobian.
