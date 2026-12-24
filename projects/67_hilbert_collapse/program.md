# Project 67: Hilbert Collapse (`hilbert_collapse.py`)

## Objective
Maximize `mean(ess/M) - 0.2 * mean(swd)` on 4D–10D targets using gradient-free quasi-Monte Carlo / Hilbert-curve tractable density proposals.

## Files
- **Mutable**: `hilbert_collapse.py` (`fit_hilbert_qmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**: Exact normalized `log_q`, zero gradients (`allow_grad=False`), `<= 10,000` evals, T2 bounded SWD & moment error, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard scrambled Sobol QMC importance sampling (`<= 10,000` evals, 0 gradients).
- **Ideas**: Hilbert space-filling curve adaptive density / 1D spline transport, adaptive QMC-fitted Gaussian/Student-t proposal, or RQMC + control variates.
