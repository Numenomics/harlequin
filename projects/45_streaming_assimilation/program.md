# Project 45: Streaming Assimilation SMC (`streaming_smc.py`)

## Objective
Minimize `total_evals / 1000.0 + 2.0 * terminal_swd` (maximize `-(total_evals / 1000.0 + 2.0 * terminal_swd)`) across `T = 5` incoming data batches `D_1, ..., D_5` while maintaining exact terminal posterior accuracy.

## Files
- **Mutable**: `streaming_smc.py` (`run_streaming_smc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-(total_evals / 1000.0 + 2.0 * terminal_swd)`
- **Hard Gate**: Exact terminal posterior accuracy (`gate_asymptotic_exact`: bounded SWD and mean error), valid normalized weights, zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Cold-restart Importance Sampling from the prior at each batch `t`.
- **Ideas**: Online / streaming SMC with incremental reweighting `w_t = w_{t-1} * L_t(theta)`, adaptive ESS-triggered resampling, and Laplace/covariance-adapted MCMC rejuvenation.
