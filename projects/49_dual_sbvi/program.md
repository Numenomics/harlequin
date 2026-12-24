# Project 49: Dual / Score-Based Variational Inference (`dual_sbvi.py`)

## Objective
Minimize SWD and marginal variance error (`-mean(swd + 0.5 * var_err)`) on correlated and multimodal targets using a tractable normalized variational density `q(theta)`.

## Files
- **Mutable**: `dual_sbvi.py` (`fit_dual_sbvi`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * var_err)`
- **Hard Gate**: Valid normalized `log_q`, beats naive `N(0, I)` prior, non-degenerate covariance, T4 projection generalization, zero NaNs, `<= 10,000` grad evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard reverse-KL diagonal Gaussian VI (score-based).
- **Ideas**: Dual / Fisher-divergence (score-matching) VI, full-rank Cholesky Gaussian VI, or Gaussian-mixture / normalizing-flow VI with exact `log_q`.
