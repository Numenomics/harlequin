# Project 21: Manifold & Billiards MCMC (`manifold_sampler.py`)

## Objective
Maximize constrained sampling efficiency on implicit nonlinear manifolds `c(theta) = 0` with hard inequality boundaries `g(theta) >= 0` while strictly satisfying constraints.

## Files
- **Mutable**: `manifold_sampler.py` (`run_manifold_hmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(min_ess / evals * 1000) - 0.5 * mean(swd)`
- **Hard Gate**: Exact constraint satisfaction (`||c(theta)|| < 1e-6`, `g(theta) >= -1e-6`), zero NaNs, `swd <= 1.5`, `wall <= 15s`.

## Baseline & Directions
- **Baseline**: Basic RATTLE-HMC with boundary rejection/reflection.
- **Ideas**: Exact time-of-impact billiard reflections inside RATTLE steps, adaptive step-size / trajectory length, or geodesic integrators.
