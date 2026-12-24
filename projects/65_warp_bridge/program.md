# Project 65: Warp Bridge (`warp_bridge.py`)

## Objective
Minimize evidence estimation RMSE (`-mean(rmse_logz)`) across analytical-evidence held-in and held-out targets under a strict `<= 1,000` target evaluation budget.

## Files
- **Mutable**: `warp_bridge.py` (`estimate_log_z`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(rmse_logz)`
- **Hard Gate**: Strictly `<= 1,000` evaluations per target, low bias across seeds, finite `log_Z`, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Laplace-fitted diagonal Gaussian importance sampling (`<= 1,000` evals).
- **Ideas**: Flow-warped bridge sampling (Meng-Wong with normalizing / affine / radial warp), defensive mixture proposals, or control-variate Stein bridge estimators.
