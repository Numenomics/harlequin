# Project 138: Ferrofluid Rosensweig Spike-Instability Samplers (`ferrofluid_rosensweig.py`)

## Objective
Maximize `ess_ratio - 0.5 * abs(log_z_err) - 1.5 * mode_tvd - 0.3 * swd` on decoy-basin multimodal posteriors (one broad catchment basin hiding 6–9 narrow high-mass satellite spikes) under `<= 12,000` evaluations (`T2`, Weighted Particles).

## Files
- **Mutable**: `ferrofluid_rosensweig.py` (`run_ferrofluid_rosensweig`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `ess_ratio - 0.5 * |log_Z_hat - log_Z_true| - 1.5 * mode_tvd - 0.3 * swd`
- **Hard Gate**: Normalized weights, zero NaNs, `|log_z_hat - true_log_z| <= 2.0`, `swd <= 3.0`, `moment_err <= 3.0`, `<= 12,000` target evaluations, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Uncoupled multi-start gradient ascent + fixed-width Gaussian mixture importance sampling (most starts collapse into the wide central decoy basin).
- **Ideas**: Evolve coupled ferrofluid droplets under target score attraction plus magnetization-weighted $1/r^3$ dipole-dipole demagnetizing repulsion ($F_{\text{dip}} \propto M_i M_j (\theta_i - \theta_j) / (\|\theta_i - \theta_j\|^2 + a^2)^{5/2}$) so occupied basins repel incoming droplets into surrounding narrow spikes, followed by zero-repulsion capillary relaxation, local Hessian scale probing, and AMIS weight calibration.
