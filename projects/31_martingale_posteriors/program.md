# Project 31: Martingale Posteriors (`martingale_update.py`)

## Objective
Generate posterior draws `theta(Y_{1:inf})` via predictive resampling rollouts that match the exact posterior while preserving martingale mean-invariance and calibrated frequentist coverage.

## Files
- **Mutable**: `martingale_update.py` (`sample_martingale_posterior`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * mean_err)`
- **Hard Gate**: Martingale mean-invariance (`mean_err <= 0.25`), T5 frequentist coverage in `[0.85, 0.98]`, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard Gaussian/DP predictive resampling rollout (`n_future=120`).
- **Ideas**: Gaussian-copula / kernel-density martingale updates, Rao-Blackwellized / antithetic predictive rollouts, or adaptive bandwidth predictive distributions.
