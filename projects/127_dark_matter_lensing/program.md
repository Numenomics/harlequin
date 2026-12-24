# Project 127: Dark-Matter Halo & Gravitational-Lensing Samplers (`dark_matter_sampler.py`)

## Objective
Maximize `mode_switch_rate + 0.05 * ess_per_1k - 2.0 * mode_tvd - 0.25 * swd` on compact multimodal "galaxies in a cosmic void" posteriors while preserving exact detailed balance (`T2`).

## Files
- **Mutable**: `dark_matter_sampler.py` (`run_dark_matter_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mode_switch_rate + 0.05 * ess_per_1k - 2.0 * mode_tvd - 0.25 * swd`
- **Hard Gate**: Bounded SWD (`<= 6.0`) and moment error (`<= 6.0`), `C >= 4` chains, zero NaNs, `<= 40,000` target evaluations per target, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Multi-chain leapfrog HMC with random wide-field cosmic initialization.
- **Ideas**: Pilot cosmic survey + frozen Plummer-Poisson dark-matter gravitational halo $\Phi_{\text{DM}}(\theta) = \sum_a G m_a (\|\theta - \xi_a\|^2 + r_c^2)^{-1/2}$ exerting long-range $1/r^2$ attraction across zero-gradient voids, coupled Baryonic/Dark-Sector replica swaps, and exact Householder Einstein-lensing deflection jumps between galaxy basins.
