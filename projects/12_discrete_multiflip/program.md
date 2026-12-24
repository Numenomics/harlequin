# Project 12: Discrete Multi-Flip MCMC (`discrete_kernel.py`)

## Objective
Improve sampling efficiency on discrete binary `{0, 1}^D` targets (Ising chains, 2D Ising grids, and binary spike-and-slab models) while preserving exact discrete target invariance.

## Files
- **Mutable**: `discrete_kernel.py` (`run_discrete_mcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `min_ess_per_eval - 2.0 * tvd`
- **Hard Gate**: Exact discrete target invariance (`marg_tvd <= 0.08`, `joint_tvd <= 0.25`), binary `{0, 1}` support, zero NaNs, `wall <= 15s`, budget `<= 40,000` calls per target.

## Baseline & Directions
- **Baseline**: Single-site Gibbs-with-Gradients (GWG) with exact MH acceptance.
- **Ideas**: Multi-site / Hamming-ball proposals, locally balanced point-wise informed proposals (Zanella / Barker / Pasarica-Gelman), cluster/Swendsen-Wang-like informed multi-flip moves, or parallel-tempered discrete proposals.
