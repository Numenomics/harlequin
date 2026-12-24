# Project 55: Lasserre SOS Moment Bounds (`lasserre_bayes.py`)

## Objective
Tighten certified moment intervals (`-mean(upper - lower)`) for first and second moments `[E[x_i], E[x_i^2]]` on `[-1, 1]^D` polynomial and exponential-family targets.

## Files
- **Mutable**: `lasserre_bayes.py` (`solve_moment_bounds`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(upper - lower)`
- **Hard Gate**: PSD `moment_matrix` (`min_eig >= -1e-8`, `M[0,0] == 1`) + **100% certified containment** of true moments (`gate_t1_certified_bounds`), `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Coarse Gauss-Legendre moment estimate with conservative certified slack and empirical PSD moment matrix.
- **Ideas**: Lasserre SOS hierarchy / SDP moment relaxation, Chebyshev polynomial envelopes, or certified Bernstein/interval quadrature tightening.
