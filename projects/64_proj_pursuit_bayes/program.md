# Project 64: Projection Pursuit Bayes (`proj_pursuit_bayes.py`)

## Objective
Maximize IS effective sample size while minimizing Pareto `k_hat` and SWD (`mean(ess/M) - 0.1 * mean(min(k_hat, 2.0)) - 0.2 * mean(swd)`) on skewed and correlated posteriors.

## Files
- **Mutable**: `proj_pursuit_bayes.py` (`fit_proj_pursuit`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.1 * mean(min(k_hat, 2.0)) - 0.2 * mean(swd)`
- **Hard Gate**: Valid normalized `log_q`, `<= 2,000` total evals (including IS), zero NaNs, bounded SWD, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Single-step mean-field Gaussian Laplace VI + exact IS.
- **Ideas**: Sequential 1D projection-pursuit density refinement (skewed/spline 1D ridge transforms with exact Jacobian), full-covariance Gaussian VI, or Householder/planar normalizing flow steps.
