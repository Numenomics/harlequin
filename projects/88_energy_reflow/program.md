# Project 88: Energy Reflow (`energy_reflow.py`)

## Objective
Maximize `mean(ess/M) - 0.2 * mean(swd)` using a strictly 1-step pushforward flow `x_1 = T(x_0)` with exact tractable `log|det grad T|` and normalized `log_q`.

## Files
- **Mutable**: `energy_reflow.py` (`fit_and_sample_energy_reflow`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**: Strictly 1-step inference map with exact `log|det grad T|` + normalized `log_q`, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Single-step diagonal Laplace affine pushforward `x_1 = mu + scale * x_0`.
- **Directions**: Rectified / energy-reflowed triangular or coupling-layer 1-step map, full Cholesky Laplace + radial/planar warp, or score-distilled 1-step flow.
