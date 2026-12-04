# Project 71: Continuous Einsum Marginalization (`cont_einsum.py`)

## Objective
Maximize `global_ess_per_sec - 2.0 * mean_err` on hierarchical linear-Gaussian models with exact analytical marginalized posteriors.

## Files
- **Mutable**: `cont_einsum.py` (`infer_global_marginal`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `global_ess_per_sec - 2.0 * mean_err`
- **Hard Gate**: Quadrature/marginalization error check + finite moments/SWD (`T2`), `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Joint HMC over `(theta, z)` returning global parameter chains.
- **Ideas**: Continuous tensor-network / Laplace-Schur marginalization of `z` given `theta`, Rao-Blackwellized conditional Gaussian updates, or Gauss-Hermite einsum contraction.
