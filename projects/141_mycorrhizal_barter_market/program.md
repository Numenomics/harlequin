# Project 141: Mycorrhizal Carbon-Phosphorus Barter Market (`mycorrhizal_barter.py`)

## Objective
Maximize `ess_ratio - 0.5 * abs(log_z_err) - 1.5 * mode_tvd - 0.3 * swd` on unequal-peak forest-niche multimodal posteriors (2 tall narrow high-flux canopy modes + 5 wider lower-peak rare mineral micro-niches holding ~28% of integral mass) under `<= 10,000` evaluations (`T2`, Weighted Particles).

## Files
- **Mutable**: `mycorrhizal_barter.py` (`run_mycorrhizal_barter`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_ratio - 0.5 * |log_Z_hat - log_Z_true| - 1.5 * mode_tvd - 0.3 * swd`
- **Hard Gate**: Normalized weights, zero NaNs, `|log_z_hat - true_log_z| <= 2.0`, `swd <= 3.0`, `moment_err <= 3.0`, `<= 10,000` target evaluations, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Carbon-only Boltzmann SMC-IS (resampling proportional solely to tempered point density $p(\theta)^\beta$, which lets tall canopy peaks drive lower-peak rare understory niches to monoculture extinction).
- **Ideas**: Implement a Walrasian Carbon-Phosphorus biological barter market where particles trade target density $C_i = p(\theta_i)^{\beta_t}$ ("Tree Carbon") against local hyphal scarcity $P_i = \hat{\rho}(\theta_i)^{-\gamma_t}$ ("Mineral Phosphorus"), clearing at volume-proportional equilibrium $\hat{\rho}(\theta) \propto p(\theta)$ before local Hessian root-guild fitting and AMIS importance calibration.
