# Project 61: General INLA (`general_inla.py`)

## Objective
Minimize marginal posterior mean, variance, and tail-quantile errors (`-mean(mean_err + var_err + tail_err)`) on hierarchical latent-Gaussian models (`eight_schools`, `hier_logistic`).

## Files
- **Mutable**: `general_inla.py` (`fit_general_inla`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(mean_err + var_err + tail_err)`
- **Hard Gate**: Valid finite marginal estimates (`var > 0`, `q05 < q95`), T4 projection generalization, `<= 5,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Global joint Laplace approximation over all parameters.
- **Ideas**: Nested Laplace / INLA hyperparameter grid integration, skewed-Gaussian / Gauss-Hermite marginal correction, or simplified Laplace marginals.
