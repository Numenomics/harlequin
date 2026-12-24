# Project 81: Continuous Wang-Landau (`continuous_wl.py`)

## Objective
Minimize `-mean(mode_tvd + 0.5 * err_logz)` on deep-well multimodal targets using a flat-histogram density-of-states estimator with a frozen `g_hat(E)` phase.

## Files
- **Mutable**: `continuous_wl.py` (`run_continuous_wl`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(mode_tvd + 0.5 * err_logz)`
- **Hard Gate**: Frozen-`g_hat` unbiasedness on `log_Z` and moments, finite normalized weights, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: 1D flat-histogram Wang-Landau (`n_adapt=800`, `n_frozen=1200`) with exact importance reweighting on `[-L, L]^D`.
- **Directions**: Continuous spline/kernel density-of-states `g_hat(E)`, `1/t` Wang-Landau schedule, replica-exchange Wang-Landau, or multi-dimensional energy+reaction-coordinate binning.
