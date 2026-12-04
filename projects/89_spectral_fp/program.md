# Project 89: Spectral Fokker-Planck (`spectral_fp.py`)

## Objective
Minimize `-mean(err_logz + err_mean + err_cov + err_q95)` on 2D–6D skewed and multimodal targets with zero random draws during solve.

## Files
- **Mutable**: `spectral_fp.py` (`solve_spectral_fp`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(err_logz + err_mean + err_cov + err_q95)`
- **Hard Gate**: Deterministic (zero RNG during solve), finite estimates (`mean`, `cov`, `q95`, `log_Z`), `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Tensor-product Gauss-Hermite quadrature around the MAP.
- **Directions**: Spectral Fokker-Planck eigenfunction / Hermite-Galerkin expansion, Smolyak sparse-grid quadrature, or multi-mode Gauss-Hermite mixture quadrature.
