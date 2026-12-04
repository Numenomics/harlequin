# Project 15: Parareal / Parallel-in-Time MCMC (`parareal_mcmc.py`)

## Objective
Accelerate fixed-noise MALA chain execution over `T = 500` steps while matching the exact serial trajectory under identical noise `u_{1:T}`.

## Files
- **Mutable**: `parareal_mcmc.py` (`run_parareal_mala`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `serial_wall / candidate_wall`
- **Hard Gate**: Exact trajectory match to the serial chain under the same noise (`max_diff < 1e-4`), zero NaNs, `wall <= 15s`.

## Baseline & Directions
- **Baseline**: Exact serial MALA execution via `jax.lax.scan`.
- **Ideas**: Parareal / Picard fixed-point iteration across time blocks, speculative parallel proposal evaluation (`vmap`) with sequential accept/reject scan, or coarse-surrogate pre-sweeps.
