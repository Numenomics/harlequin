# 92: Lanczos Pseudo-Marginal MCMC (`lanczos_pm_mcmc.py`)

Implement **Lanczos Pseudo-Marginal MCMC** on spatial Gaussian Process hyperparameter posteriors, replacing `O(n^3)` exact Cholesky `log_prob` with matvec-only Krylov/Lanczos + CG (`target.matvec(theta, v)`) and a strictly positive unbiased likelihood estimator.

## Setup
- **Representation**: MCMC Stream (`harness_mcmc_stream.py` / `T2`)
- **Mutable file**: `lanczos_pm_mcmc.py` (`run_chains`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `gp_spatial_96`, `gp_spatial_128`
  - Held-out: `gp_spatial_3p_112`

## Metric & Gates
- **Primary Metric** (higher is better): `min_ess_per_1k_matvecs - 0.5 * swd`
- **Hard Gate**:
  - Unbiased positive likelihood estimator / bounded SWD (`<= 1.0`) and moment error (`<= 0.5`) vs exact GP posterior
  - Zero NaNs/Infs, matvec budget cap respected, `wall <= 10s`
- **Baseline**: Exact Cholesky-based RWMH (`target.log_prob` charges `n_obs` matvecs per call).

## Research Directions
- Replace exact Cholesky with Russian-roulette / unbiased Stochastic Lanczos Quadrature for `log|K(theta)|` and CG for `y^T K(theta)^{-1} y` using `target.matvec`.
- Use correlated pseudo-marginal random numbers (common Hutchinson probes across proposal and current state) or variance-reduced preconditioned CG.
