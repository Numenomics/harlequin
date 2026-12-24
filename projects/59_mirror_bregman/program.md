# Project 59: Mirror / Bregman MCMC (`mirror_sampler.py`)

## Objective
Maximize minimum split-ESS per 1k draws while minimizing SWD (`mean(min_ess_per_1k) - 0.5 * mean(swd)`) on positive-orthant and simplex posteriors.

## Files
- **Mutable**: `mirror_sampler.py` (`sample_mirror`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(min_ess_per_1k) - 0.5 * mean(swd)`
- **Hard Gate**: Strict constraint satisfaction (zero boundary violations), T2 start-invariance and bounded SWD, zero NaNs, `<= 30,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard Euclidean HMC with log (orthant) and stick-breaking (simplex) unconstrained transforms.
- **Ideas**: Bregman / Mirror HMC with entropic or Burg-entropy mirror maps, dual-space symplectic integrators, or Hessian-preconditioned mirror dynamics.
