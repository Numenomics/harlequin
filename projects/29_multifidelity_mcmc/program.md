# Project 29: Multifidelity MCMC (`multifidelity.py`)

## Objective
Maximize fine-grid effective sample size per 1,000 coarse-equivalent cost units (`fine_ess_per_1k_cost`) while maintaining exact unbiasedness with respect to the fine-grid posterior.

## Files
- **Mutable**: `multifidelity.py` (`run_multifidelity_mcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `fine_ess_per_1k_cost - 0.5 * swd`
- **Hard Gate**: Fine-grid asymptotic exactness (`T2`) with empirical mean-consistency across replicates (`tol_sigma=3.5`), total cost `<= 10,000` coarse units (coarse=1, medium=10, fine=100), zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Single-level MALA on the fine-grid solver (`level=2`, 90 evals = 9,000 coarse units).
- **Ideas**: Delayed-acceptance / telescoping multilevel MCMC (coarse -> medium -> fine), multilevel importance reweighting, or coupled MLMC estimators.
