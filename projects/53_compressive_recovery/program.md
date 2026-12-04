# Project 53: Compressive Recovery (`compressive_bayes.py`)

## Objective
Maximize IS effective sample size while minimizing SWD (`mean(ess/M) - 0.2 * mean(swd)`) using gradient-free orthogonal/compressive density recovery.

## Files
- **Mutable**: `compressive_bayes.py` (`fit_compressive_bayes`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**: Zero gradients (`allow_grad=False`), valid normalized `log_q`, `<= 2,000` total evals (including IS), zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Low-order orthogonal basis least-squares density fit (`<= 512` evals) + exact IS.
- **Ideas**: L1/OMP sparse Hermite/Legendre basis recovery, full-covariance quadratic fit, or mixture-of-Gaussians compressive surrogate.
