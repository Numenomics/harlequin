# Project 28: Controlled Diffusions (`diffusion_bridge.py`)

## Objective
Maximize normalized ESS (`mean(ess/M)`), minimize `log_Z` variance across seeds, and minimize SWD on 32-step annealed diffusion bridges.

## Files
- **Mutable**: `diffusion_bridge.py` (`run_controlled_ais`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mean(ess/M) - 0.5 * std(log_Z) - 0.2 * swd`
- **Hard Gate**: Unbiased Jarzynski `log_Z` across seeds (`|mean(Z_hat) - Z_true| <= 3.5 * SE`), finite normalized weights, bounded SWD, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Uncontrolled 32-step annealed MALA (AIS) with exact Jarzynski path weights.
- **Ideas**: Learned/variational controlled drift `u_t(x)` with Radon-Nikodym / Girsanov path weights (Controlled Monte Carlo Diffusions / Path Integral Control), adaptive `beta_k` schedule, or HMC transition kernels.
