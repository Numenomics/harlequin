# Project 44: Particle Belief Propagation (`particle_bp.py`)

## Objective
Minimize SWD and marginal error (`-mean(swd + 0.5 * marginal_err)`) on chain and 2D grid pairwise graphical models (`chain_mrf_8d`, `grid_mrf_3x3`).

## Files
- **Mutable**: `particle_bp.py` (`run_particle_bp`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + 0.5 * marginal_err)`
- **Hard Gate**: Non-degenerate draws (`min_eig > 1e-4`), finite moments, T4 projection generalization, zero NaNs, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Mean-field local independent factor approximation.
- **Ideas**: Particle Belief Propagation (PBP) with importance-weighted message passing, Gaussian/Tree-Reweighted BP, or damped loopy BP + Gibbs/joint sampling.
