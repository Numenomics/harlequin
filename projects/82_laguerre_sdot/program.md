# Project 82: Laguerre SDOT (`laguerre_sdot.py`)

## Objective
Maximize `mean(ess/M) - 0.2 * mean(swd)` on non-convex and multimodal 4D–10D targets using a tractable density.

## Files
- **Mutable**: `laguerre_sdot.py` (`fit_and_sample_laguerre_sdot`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.2 * mean(swd)`
- **Hard Gate**: Exact normalized `log_q`, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Equal-weight k-means Voronoi Gaussian mixture importance sampling.
- **Directions**: Semi-discrete optimal transport (Laguerre-Voronoi power diagrams with dual weights optimized for target mass), anisotropic cell covariances, or piecewise-affine transport maps.
