# Project 24: Active Simulation-Based Inference (`sbi_loop.py`)

## Objective
Minimize posterior SWD and mean error on likelihood-free simulators within `<= 2,000` simulator calls while maintaining calibrated TARP/SBC frequentist coverage.

## Files
- **Mutable**: `sbi_loop.py` (`fit_tsnpe`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * mean_err)`
- **Hard Gate**: TARP/SBC 90% coverage in `[0.80, 0.99]`, `<= 2,000` simulator calls, zero NaNs, `wall <= 15s`.

## Baseline & Directions
- **Baseline**: 3-round Truncated Sequential NPE (TSNPE) with a polynomial-feature conditional Gaussian density estimator.
- **Ideas**: Mixture Density Network (MDN) / normalizing flow conditional estimator, active acquisition (BALD / expected information gain) for round-2/3 queries, or conformalized NPE.
