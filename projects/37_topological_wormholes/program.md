# Project 37: Topological Wormholes (`wormhole_sampler.py`)

## Objective
Maximize `mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd` on separated multimodal targets (`gmm_4mode_10d`, `gmm_8mode_20d`) while preserving exact detailed balance.

## Files
- **Mutable**: `wormhole_sampler.py` (`run_wormhole_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd`
- **Hard Gate**: Bounded SWD (`<= 2.5`) and moment error (`<= 2.5`), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard HMC + large-step random-walk MH mixture.
- **Ideas**: Wormhole / mode-jumping involutive MCMC, learned mode-skeleton teleportation proposals with exact Jacobian MH, or parallel-tempering / annealed wormhole bridges.
