# Project 62: Fourier / Intractable Convolution Bayes (`fourier_bayes.py`)

## Objective
Minimize posterior mean and variance error (`-mean(mean_err + var_err)`) on intractable convolution and alpha-stable noise likelihoods using only simulator evaluations.

## Files
- **Mutable**: `fourier_bayes.py` (`estimate_fourier_bayes`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(mean_err + var_err)`
- **Hard Gate**: Simulator-only (zero closed-form likelihood calls), finite positive variance, T3 tunable stability, `<= 50,000` sim evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Simple ABC rejection on robust median/IQR summary statistics.
- **Ideas**: Empirical characteristic function (ECF) / Fourier-space synthetic likelihood, kernel-smoothed ABC, or SMC-ABC with frequency-domain discrepancy.
