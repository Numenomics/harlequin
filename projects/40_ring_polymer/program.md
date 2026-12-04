# Project 40: Ring-Polymer / Path-Integral MCMC (`ring_polymer.py`)

## Objective
Maximize `mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd` on separated double-well / multimodal targets while preserving exact marginal invariance.

## Files
- **Mutable**: `ring_polymer.py` (`run_ring_polymer_mcmc`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `mode_switch_rate - 2.0 * mode_tvd - 0.2 * swd`
- **Hard Gate**: Exact marginal invariance of physical coordinates (`gate_asymptotic_exact`: bounded SWD and moment error), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Classical HMC (`P = 1` bead) with dispersed initialization.
- **Ideas**: Ring-Polymer HMC (`P > 1` coupled beads with normal-mode/Cayley integrator), centroid-mode decoupling, or path-integral tunneling with exact MH acceptance.
