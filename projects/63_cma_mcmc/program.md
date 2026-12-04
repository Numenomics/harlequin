# Project 63: CMA-MCMC (`cma_mcmc.py`)

## Objective
Maximize minimum split-ESS per 1k draws while minimizing SWD (`mean(min_ess_per_1k) - 0.5 * mean(swd)`) on ill-conditioned 10D–20D targets without autodiff.

## Files
- **Mutable**: `cma_mcmc.py` (`sample_cma_mcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(min_ess_per_1k) - 0.5 * mean(swd)`
- **Hard Gate**: Zero autodiff calls (`allow_grad=False`), T2 start-invariance and bounded SWD, zero NaNs, `<= 80,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Affine-Invariant Ensemble Sampler (`emcee` two-group red/blue stretch move).
- **Ideas**: CMA-ES covariance-adapted two-group DE-MCMC / preconditioned t-walk, adaptive differential evolution, or subspace ensemble proposals.
