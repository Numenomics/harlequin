# Project 47: Meta-Learned / Dimension-Agnostic MCMC Kernel (`meta_kernel.py`)

## Objective
Maximize `mean(min_ess_per_1k) - 0.5 * mean(swd)` across multiple dimensions (`d = 4, 10, 20`) using a single dimension-agnostic `MetaKernel` class.

## Files
- **Mutable**: `meta_kernel.py` (`MetaKernel`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(min_ess_per_1k) - 0.5 * mean(swd)`
- **Hard Gate**: Exact MH detailed balance across all dimensions (`gate_asymptotic_exact`), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Fixed-step HMC applied across `d = 4, 10, 20`.
- **Ideas**: Dimension-scaling step-size adaptation (dual averaging), online diagonal/low-rank mass-matrix preconditioning, or learned local-global MH kernel mixing.
