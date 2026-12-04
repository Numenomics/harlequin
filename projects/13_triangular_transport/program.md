# Project 13: Triangular Transport Maps (`transport.py`)

## Objective
Design fast, expressive monotone triangular transport maps (`z -> T(z)`) that achieve high IS-ESS, low Pareto `k_hat`, and low Sliced Wasserstein Distance (SWD) on non-Gaussian 10D targets within a strict 5-second CPU budget.

## Files
- **Mutable**: `transport.py` (`fit_and_sample`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.1 * mean(min(k_hat, 2.0)) - 0.2 * mean(swd)`
- **Hard Gate**: Exact lower-triangular Jacobian (`triu(J, 1) == 0`), strict monotonicity (`diag(J) > 0`), analytical `log_det_fn` matching `slogdet(J)` within `1e-5`, zero NaNs, `wall <= 5.0s`.

## Baseline & Directions
- **Baseline**: Diagonal-plus-linear Gaussian affine triangular transport map (`T(z) = mu + L z`).
- **Ideas**: Nonlinear polynomial / integrated-positive-spline / neural autoregressive / rational-quadratic spline triangular maps (Knothe-Rosenblatt transport) with closed-form diagonal derivatives.
