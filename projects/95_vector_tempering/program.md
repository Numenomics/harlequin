# 95: Vector-Temperature SMC (`vector_tempering.py`)

You are researching **Vector-Temperature Sequential Monte Carlo** — replacing scalar geometric tempering `beta in [0, 1]` with per-datum vector temperatures `beta in [0, 1]^N` on outlier-contaminated / conflicting-likelihood regression posteriors, strictly reaching `beta = 1`.

## Setup
- **Representation**: Weighted Particles (`harness_weighted_particles.py` / `T2`)
- **Mutable file**: `vector_tempering.py` (`run_vector_tempering`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `outlier_reg_2d`, `outlier_reg_4d`
  - Held-out: `outlier_reg_6d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(ess/M) - 0.5 * std(log_Z) - 0.2 * swd`
- **Hard Gate**:
  - Unbiased `log_Z` across seeds (`z_bias <= max(1.0, 3*z_std + 0.3)`)
  - Strictly reaches `final_beta == 1.0`, finite normalized weights, zero NaNs, `wall <= 10s`
- **Baseline**: Scalar geometric SMC tempering (`beta in [0, 1]`).

## Research Directions
- Adaptive per-datum temperature increments `Delta beta_n` that temper high-variance / outlier data points gently while advancing clean inlier data points first, then bringing all `beta_n -> 1.0`.
- Optimize the `Delta beta` vector at each SMC step to maximize conditional ESS (`CESS`) or minimize weight variance while advancing `sum(beta)`.
