# Project 39: Stein Game / KSD Pushforward (`stein_game.py`)

## Objective
Minimize SWD and marginal variance error (`-mean(swd + 0.5 * var_err)`) using an implicit pushforward generator `G_phi(z)` trained by minimizing Kernelized Stein Discrepancy (KSD) against target scores (without target samples).

## Files
- **Mutable**: `stein_game.py` (`fit_and_sample_stein_game`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * var_err)`
- **Hard Gate**: Non-degenerate covariance (`min_eig > 1e-4`), beats naive `N(0, I)` prior, T4 projection generalization, zero NaNs, `<= 10,000` grad evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Diagonal-linear pushforward `G_phi(z) = mu + exp(log_std) * z` minimizing RBF KSD via SPSA + Adam.
- **Ideas**: Full lower-triangular Cholesky / MLP pushforward, minimax Stein critic (`sup_f E[T_p f]`), multi-scale / IMQ Stein kernels, or control-variate KSD gradients.
