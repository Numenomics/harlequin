# 98: Lévy Bridge Heavy-Tailed Sampling (`levy_bridge.py`)

You are researching **Lévy Bridge / Heavy-Tailed Controlled Diffusion & AIS** — replacing Gaussian reference bridges with Student-t / alpha-stable Lévy bridges to capture extreme tails (`nu = 1.0, 1.5, 2.5`) with unbiased `log_Z` and accurate `q99` tail quantiles.

## Setup
- **Representation**: Weighted Particles (`harness_weighted_particles.py` / `T2`)
- **Mutable file**: `levy_bridge.py` (`run_levy_bridge`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `cauchy_2d`, `student_t_1p5_4d`
  - Held-out: `student_t_2p5_6d`, `cauchy_4d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(ess/M) - 0.5 * tail_q99_err - 0.2 * err_logz`
- **Hard Gate**:
  - Unbiased `log_Z` across seeds on heavy-tailed targets (`z_bias <= max(1.5, 3*z_std + 0.5)`)
  - Finite normalized weights, zero NaNs, `wall <= 10s`
- **Baseline**: Gaussian AIS from `N(0, 2.5^2 I)` with geometric schedule.

## Research Directions
- Heavy-tailed Student-t / Cauchy reference prior `p_0(x)` matched in tail index so importance weights remain bounded at infinity.
- Radial / heavy-tailed MCMC rejuvenation kernels (e.g., stereographic / radial-scaling or multiplicative RWMH) during annealing.
