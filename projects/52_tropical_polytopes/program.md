# Project 52: Tropical Polytopes (`tropical_approx.py`)

## Objective
Maximize IS effective sample size while minimizing SWD and Pareto `k_hat` (`mean(ess/M) - 0.2 * mean(swd) - 0.1 * mean(min(k_hat, 2.0))`) on piecewise-linear / max-plus / skewed targets.

## Files
- **Mutable**: `tropical_approx.py` (`fit_tropical_approx`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.2 * mean(swd) - 0.1 * mean(min(k_hat, 2.0))`
- **Hard Gate**: Valid normalized `log_q`, zero NaNs, bounded SWD, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Simple Laplace Gaussian IS around the numerical MAP estimate.
- **Ideas**: Piecewise-linear tropical polytope mixture / asymmetric Laplace / Student-t mixture proposals with exact normalized `log_q`.
