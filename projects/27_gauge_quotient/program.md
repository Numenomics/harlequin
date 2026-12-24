# Project 27: Gauge-Quotient MCMC (`gauge_fixer.py`)

## Objective
Maximize symmetry-invariant effective sample size per 1k evaluations (`min_ess_invariant_per_1k`) while maintaining exact distributional accuracy on rotation- and scale-symmetric bilinear/matrix-factorization targets.

## Files
- **Mutable**: `gauge_fixer.py` (`run_gauge_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `min_ess_invariant_per_1k - 0.5 * swd_inv`
- **Hard Gate**: Exact invariance on symmetry-invariant observables (`u*v` / `W W^T` SWD <= 1.5 and moment error <= 1.5), zero NaNs, `<= 40,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Unconstrained HMC (`step_size=0.05`, `n_leapfrog=6`).
- **Ideas**: Quotient-space / Riemannian gauge fixing (e.g., QR/polar decomposition, slice-aware scale-group moves, or orthogonal projection of momentum onto the horizontal subspace).
