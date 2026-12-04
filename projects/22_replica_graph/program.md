# Project 22: Replica Exchange Graph (`replica_graph.py`)

## Objective
Maximize round-trip rate and mode-weight accuracy on separated multimodal targets (`gmm_4mode_10d`, `gmm_8mode_20d`) while maintaining exact marginal invariance at the cold target node (`beta = 1`).

## Files
- **Mutable**: `replica_graph.py` (`run_parallel_tempering`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `round_trip_rate - 2.0 * mode_tvd - 0.2 * swd`
- **Hard Gate**: Exact marginal invariance at `beta = 1` (`mode_tvd <= 0.25`, `swd <= 3.0`), zero NaNs, `wall <= 15s`.

## Baseline & Directions
- **Baseline**: 1D non-reversible DEO Parallel Tempering (`K = 8` replicas).
- **Ideas**: Adaptive NRPT temperature schedule (Syed et al. 2022), tree/graph replica topologies, variational/NRPT hybrid reference priors, or HMC local kernels.
