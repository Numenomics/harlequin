# Project 38: Implicit Wasserstein Gradient Flows (`implicit_wgf.py`)

## Objective
Minimize SWD and marginal variance error (`-mean(swd + 0.5 * var_err)`) using an amortized pushforward generator `G_phi(z)` fitted solely from target score evaluations (no target samples).

## Files
- **Mutable**: `implicit_wgf.py` (`fit_and_sample_wgf`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * var_err)`
- **Hard Gate**: Non-degenerate covariance (`min_eig > 1e-4`), beats naive `N(0, I)` prior, T4 projection generalization, zero NaNs, `<= 10,000` grad evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Amortized diagonal-linear pushforward `G_phi(z) = mu + sigma * z` fitted via reverse-KL.
- **Ideas**: Full lower-triangular / Cholesky pushforward `L z + mu`, implicit Wasserstein-2 gradient flow (JKO / particle-amortized WGF), or multi-step neural/spline transport maps.
