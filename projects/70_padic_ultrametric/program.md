# Project 70: p-adic Ultrametric (`padic_sampler.py`)

## Objective
Maximize `mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd` on rugged hierarchical 4-mode and 8-mode mixtures.

## Files
- **Mutable**: `padic_sampler.py` (`sample_padic_ultrametric`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd`
- **Hard Gate**: Exact detailed balance / bounded SWD & moment error, zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Multi-chain HMC interleaved with isotropic Gaussian mode-jump MH proposals.
- **Ideas**: Ultrametric / p-adic ball-tree mode-jump proposals, hierarchical Bruhat-Tits tree MH kernels, or wormhole/mode-reflected involution proposals.
