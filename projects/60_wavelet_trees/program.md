# Project 60: Wavelet Trees (`wavelet_tree.py`)

## Objective
Maximize IS effective sample size and normalizing-constant accuracy (`mean(ess/M) - 0.5 * mean(|log_Z_hat - log_Z_true|)`) on 2D–6D multi-scale targets.

## Files
- **Mutable**: `wavelet_tree.py` (`fit_wavelet_tree`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.5 * mean(|log_Z_hat - log_Z_true|)`
- **Hard Gate**: Non-negative normalized `log_q`, zero gradients (`allow_grad=False`), `<= 10,000` total evals, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Uniform-resolution coarse box-grid Haar density approximation (`<= 1,024` evals) + exact IS.
- **Ideas**: Adaptive dyadic kd-tree / Haar wavelet splitting based on within-cell log-prob variation, sparse wavelet thresholding, or stratified cell quadrature.
