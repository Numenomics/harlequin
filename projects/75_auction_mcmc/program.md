# Project 75: Auction MCMC (`auction_mcmc.py`)

## Objective
Maximize `worst_mode_or_tail_ess_per_1k - 0.5 * swd` across multimodal and heavy-tailed targets without introducing allocation bias.

## Files
- **Mutable**: `auction_mcmc.py` (`run_auction_mcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `worst_mode_or_tail_ess_per_1k - 0.5 * swd`
- **Hard Gate**: Unbiasedness of aggregated estimator (zero allocation bias across seeds), finite normalized weights, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Equal-compute parallel MALA chains across all targets (`log_w = 0`).
- **Directions**: Optimal compute-auction / Thompson-style chain allocation with unbiased importance reweighting or martingale-preserving swap-free/coupled estimators, adaptive preconditioned MALA/HMC per chain.
