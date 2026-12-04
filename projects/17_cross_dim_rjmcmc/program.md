# Project 17: Cross-Dimensional RJMCMC (`jump_map.py`)

## Objective
Maximize trans-dimensional model switching rate across nested regression models `K in {1, 2, 3}` while maintaining exact cross-dimensional detailed balance against analytical posterior model probabilities `p(M_k | D)`.

## Files
- **Mutable**: `jump_map.py` (`run_rjmcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `model_switch_rate - 3.0 * model_tvd`
- **Hard Gate**: Exact cross-dimensional detailed balance (`model_tvd <= 0.08`), zero NaNs, `wall <= 15s`, budget `<= 80,000` calls per target.

## Baseline & Directions
- **Baseline**: Naive prior-draw birth/death RJMCMC with within-model RWM.
- **Ideas**: Laplace/empirical-covariance matched birth/death diffeomorphisms, Brooks et al. (2003) centering/order-1 moment matching, or non-reversible lifted birth/death proposals.
