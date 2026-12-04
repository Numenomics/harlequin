# Project 87: Discrete Energy Flow Matching (`discrete_energy_fm.py`)

## Objective
Maximize `mean(ess/M) - 0.5 * mean(err_logz)` on enumerable binary Ising and factor models.

## Files
- **Mutable**: `discrete_energy_fm.py` (`run_discrete_energy_fm`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.5 * mean(err_logz)`
- **Hard Gate**: Unbiased `log_Z` across seeds on enumerable discrete benchmark, finite normalized weights, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Discrete Annealed Importance Sampling (AIS) with Gibbs-With-Gradient (GWG) kernels.
- **Directions**: Energy-based discrete flow matching / continuous-time Markov chain (CTMC) bridges with exact Radon-Nikodym / Girsanov importance weights.
