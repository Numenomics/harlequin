# 99: Alpha-Divergence Manifold Flow (`alpha_manifold_flow.py`)

You are researching **Alpha-Divergence Manifold Flows** — moving beyond mode-seeking reverse-KL Gaussian VI (`alpha = -1`) to mass-covering alpha-divergences (`alpha > 0`, e.g., `alpha = 0.5` or chi-squared) and normalizing / coupling flows with exact `log_q` under a strict `<= 2,000` target evaluation budget.

## Setup
- **Representation**: Tractable Density (`harness_tractable_density.py` / `T2`)
- **Mutable file**: `alpha_manifold_flow.py` (`fit_and_sample_alpha_flow`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `bimodal_gmm_4d`, `skew_banana_4d`
  - Held-out: `trimodal_gmm_6d`, `skew_student_6d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(ess/M) - 0.5 * mean(mode_tvd_or_swd)`
- **Hard Gate**:
  - Valid normalized `log_q` (unbiased `log_Z` check), `<= 2,000` target evaluations during fit
  - Zero NaNs/Infs, `wall <= 10s`
- **Baseline**: Reverse-KL natural-gradient diagonal Gaussian VI (`alpha = -1`) + IS polishing.

## Research Directions
- Mass-covering alpha-divergence / forward-KL / Rényi VI updates using importance-weighted gradient estimators.
- Mixture-of-Gaussians or RealNVP / planar / spline coupling flow trained within `<= 2,000` evaluations.
