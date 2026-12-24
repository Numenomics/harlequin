# Project 25: Functional Tensor-Train Cross (`ftt_cross.py`)

## Objective
Maximize Importance Sampling ESS and `log Z` accuracy on 4D–8D non-Gaussian targets using a gradient-free Tensor-Train cross-approximation (`allow_grad=False`, `<= 20,000` evals).

## Files
- **Mutable**: `ftt_cross.py` (`fit_ftt_cross`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.5 * mean(|log_Z_hat - log_Z_true|)`
- **Hard Gate**: Non-negative normalized `log_q`, zero gradients (`grad_count == 0`), `<= 20,000` evals, zero NaNs, `wall <= 15s`.

## Baseline & Directions
- **Baseline**: Fixed-rank (`r = 3`) piecewise-constant Tensor-Train cross-approximation.
- **Ideas**: Squared-TT (`q(x) = f(x)^2 / Z` using Chebyshev polynomials + DMRG/2-site cross), adaptive rank allocation, or importance-weighted TT-cross refinement.
