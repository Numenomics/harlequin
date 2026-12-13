# Project 126: Fractal Romanesco Phyllotaxis (`romanesco_phyllotaxis.py`)

## Objective
Maximize `mean(ess_ratio) - 0.15 * mean(min(khat, 2.0)) - 0.5 * mean(swd)` on multiscale spiral, core-halo ring, crescent, and starburst posteriors under a strict gradient-free budget of `<= 1,500` log-density evaluations.

## Files
- **Mutable**: `romanesco_phyllotaxis.py` (`fit_and_sample_romanesco`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess / M) - 0.15 * mean(min(khat, 2.0)) - 0.5 * mean(resampled_swd)`
- **Hard Gate**: Exact normalized `log_q` (`|log_z_hat - true_log_z| <= 2.0`), `swd <= 2.0`, `moment_err <= 2.0`, `<= 1,500` gradient-free `log_prob` calls during fit, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Random Gaussian Monte Carlo probe cloud fitted to a single full-covariance Gaussian importance proposal.
- **Ideas**: Self-similar multi-generation Vogel-Fibonacci golden-angle spirals ($r_k \propto \sqrt{k}$, $\theta_k = 2\pi k / \phi^2$) lifted to $D$ dimensions via generalized golden/plastic Kronecker lattices, recursive bud sprouting at golden scale ratios $\phi^{-m}$, local covariance estimation from sub-floret evaluations, and zero-extra-eval importance-weighted EM over all evaluated phyllotaxis probes.
