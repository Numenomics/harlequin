# Project 18: Fixed-Point / Zero-Autodiff VI (`fixed_point_vi.py`)

## Objective
Minimize Sliced Wasserstein Distance and moment error using a derivative-free variational inference method under a strict `<= 2,000` log-density evaluation budget and zero autodiff calls (`allow_grad=False`).

## Files
- **Mutable**: `fixed_point_vi.py` (`fit_bbvi`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * moment_err)`
- **Hard Gate**: Zero autodiff calls (`grad_count == 0`), valid normalized variational density, `<= 2,000` log-density evals, zero NaNs, `wall <= 15s`.

## Baseline & Directions
- **Baseline**: Black-Box VI (REINFORCE / score-function estimator with Leave-One-Out control variate).
- **Ideas**: Fixed-point Gaussian VI via Stein/score-free moment matching, importance-weighted / self-normalized fixed-point updates, or natural-gradient REINFORCE with Rao-Blackwellization.
