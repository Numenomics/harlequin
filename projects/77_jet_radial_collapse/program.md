# 77: Taylor-Mode AD Radial-Ray Collapse (`jax.experimental.jet`)

You are researching **Taylor-Mode AD Radial-Ray Collapse** in Mahalanobis polar coordinates (`theta = mu + r * u`) on skewed, heavy-tailed, and funnel targets.

## Setup
- **Representation**: Tractable Density (`harness_tractable_density.py` / `T2`)
- **Mutable file**: `jet_radial_collapse.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `neals_funnel_10d`, `ill_cond_gaussian_100d`
  - Held-out: `student_t_10d`, `neals_funnel_20d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(is_ess / M) - 0.1 * mean(min(k_hat, 2.0)) - 0.2 * mean(swd)`
- **Hard Gate**:
  - Exact normalized `log_q` (finite, matching the proposal density)
  - Finite Pareto `k_hat` and positive `is_ess`, zero NaNs
  - Budget cap respected (`CountedTarget`), wall-clock time `< 20.0s`
- **Baseline**: Standard Laplace / diagonal-Gaussian importance sampling in Cartesian coordinates.

## Research Directions
- Estimate `(mu, L)` via optimization/Laplace, sample unit directions `u` on `S^{d-1}`, and propagate 1D Taylor series along rays `r -> log_p(mu + r * L @ u)` using `jax.experimental.jet`.
- Fit a tractable 1D radial proposal `q(r | u)` (e.g., Spline / Student-t / Gamma-mixture in `r^{d-1}`) with exact polar Jacobian `-(d - 1) log r - log|det L|` so `log_q(theta)` remains exact and normalized.
