# Project 34: Gibbs Posteriors (`gibbs_calibrator.py`)

## Objective
Minimize credible interval width and held-out negative log-likelihood while maintaining calibrated frequentist coverage on misspecified heavy-tailed and outlier-contaminated regression regimes.

## Files
- **Mutable**: `gibbs_calibrator.py` (`sample_gibbs_posterior`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(ci_width + held_out_nll + 5.0 * max(0, 0.88 - cov))`
- **Hard Gate**: Empirical coverage in `[0.85, 0.98]`, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard Bayes (`eta = 1.0`, standard Gaussian log-likelihood).
- **Ideas**: SafeBayes / CV-calibrated generalized Bayes temperature `eta`, Huberized or Student-t robust loss functions, or sandwich-variance / bootstrap-calibrated Gibbs posteriors.
