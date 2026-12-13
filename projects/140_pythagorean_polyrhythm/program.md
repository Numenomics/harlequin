# Project 140: Pythagorean Prime-Harmonic Polyrhythmic Lissajous Integrators (`pythagorean_polyrhythm.py`)

## Objective
Maximize `-(log_z_rmse + mean_rmse + var_rmse)` across $R = 8$ independent replicates on rotated non-Gaussian posteriors under `<= 320` calls per replicate while preserving **strict finite-sample unbiasedness** $\mathbb{E}[\hat{Z}] = Z_{\text{true}}$ (`T0`, Functional).

## Files
- **Mutable**: `pythagorean_polyrhythm.py` (`estimate_polyrhythm_functionals`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-(RMSE(log_Z_hat) + RMSE(mean_hat) + RMSE(var_hat))` across $R = 8$ replicates
- **Hard Gate**: `T0` finite-sample unbiasedness on $Z$ across 8 replicates (`check_unbiased_z(..., tol_sigma=3.5)`), `<= 320` evaluations per replicate, finite outputs, positive variances, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Fixed Gaussian reference + i.i.d. random Monte Carlo importance sampling (`320` calls).
- **Ideas**: Seed-independent deterministic Hessian chart $(\mu_0, L_0)$, 1D continuous Lissajous polyrhythm driven by $\mathbb{Q}$-independent prime-logarithm frequencies $\omega_d = \ln p_d$ with one uniform random chord phase $\boldsymbol{\varphi} \sim \mathrm{Unif}([0, 2\pi)^D)$, triangle-folded Chebyshev-arcsine uniformization + antipodal pairing, and raised-cosine Hann acoustic mastering weights $\sum_n w_{\text{Hann}}(n) = 1$ (preserving exact $\mathbb{E}_{\boldsymbol{\varphi}}[\hat{Z}] \equiv Z_{\text{true}}$ while suppressing finite-window beat leakage).
