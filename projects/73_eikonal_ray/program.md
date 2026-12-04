# Project 73: Eikonal Ray (`eikonal_ray.py`)

## Objective
Maximize `mean(min_ess_per_1k) - 0.5 * mean(swd)` on sharp-interface / piecewise-smooth (Laplace, sharp-ridge) targets.

## Files
- **Mutable**: `eikonal_ray.py` (`sample_eikonal_ray`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(min_ess_per_1k) - 0.5 * mean(swd)`
- **Hard Gate**: Exact involution / MH detailed balance (`T2` bounded SWD & moment error), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard leapfrog HMC with subgradients and MH acceptance.
- **Ideas**: Exact specular/Snell-law ray reflection at nonsmooth interfaces, event-driven piecewise-deterministic HMC, or reflexive PDMP.
