# 96: Zero-Waste MCMC Trace Recycling (`zero_waste_recycle.py`)

You are researching **Zero-Waste MCMC Trace Recycling** — extracting unbiased variance reduction from the full raw HMC trace `(warmup_draws, post_draws, proposed_draws, accept_probs, log_p_vals)` without introducing bias from early non-stationary warmup states.

## Setup
- **Representation**: Weighted Particles (`harness_weighted_particles.py` / `T2`)
- **Mutable file**: `zero_waste_recycle.py` (`recycle_trace`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `skew_banana_2d`, `corr_gaussian_6d`
  - Held-out: `student_t_5d`, `corr_gaussian_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `-mean(moment_mse + quantile_mse)`
- **Hard Gate**:
  - Zero systematic bias from early non-stationary warmup states (`moment_mse <= 0.35`, `quantile_mse <= 0.25`)
  - Normalized weights (`sum(w) == 1`, `w >= 0`), zero NaNs, `wall <= 10s`
- **Baseline**: Standard post-warmup HMC estimator discarding warmup and rejected proposals.

## Research Directions
- Rao–Blackwellized Metropolis–Hastings recycling of rejected proposals using `accept_probs` (`(1 - alpha) * x_cur + alpha * x_prop` weights).
- Automated stationarity detection (split-Rhat / Geweke / tail-ESS check on `warmup_draws`) to safely include only the stationary tail of warmup.
