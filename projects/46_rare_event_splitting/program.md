# Project 46: Rare-Event Splitting (`tail_splitting.py`)

## Objective
Maximize `-mean(abs(log10(p_hat / p_true)))` when estimating rare tail probabilities `P(g(theta) > c) ~ 1e-4` on analytical targets (`norm_8d_tail`, `chi2_10d_tail`).

## Files
- **Mutable**: `tail_splitting.py` (`run_tail_splitting`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(abs(log10(p_hat / p_true)))`
- **Hard Gate**: Unbiasedness (`gate_finite_unbiased` across seeds), bounded log10 error (`<= 1.5`), valid normalized weights, zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Naive inflated-scale Importance Sampling.
- **Ideas**: Multilevel Splitting (Subset Simulation / Au-Beck) with adaptive quantile levels and MH rejuvenation, or Cross-Entropy / adaptive IS tilting.
