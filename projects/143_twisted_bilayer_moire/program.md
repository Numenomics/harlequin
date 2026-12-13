# Project 143: Twisted Bilayer Moiré Spectral Demodulator (`twisted_bilayer_moire.py`)

## Objective
Maximize `-(swd + 0.5 * energy_distance + 2.0 * mmd_rbf)` on high-contrast multi-scale corrugated interference posteriors (25–45 separated optical-lattice dimples with 400x–990x peak-to-trough contrast in 4D–6D) under a strict **gradient-free (`allow_grad = False`) `<= 900` `log_prob` evaluation budget** (`T4`, Implicit Generator).

## Files
- **Mutable**: `twisted_bilayer_moire.py` (`generate_moire_samples`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-(mean_swd + 0.5 * mean_ed + 2.0 * mean_mmd)`
- **Hard Gate**: Zero NaNs, `<= 900` `log_prob` evaluations per target, `gate_projection_generalization` (`min_held_out = -10.0`), `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Random/Sobol 880-point importance-resampled KDE generator (undersamples the 35+ interference dimples and smears samples across destructive-interference nodal troughs).
- **Ideas**: Probe $\log p(\theta)$ along a Bilayer Moiré Grating — 1D axial crystal lines paired with magic-angle twisted shear lines $t(e_a + \alpha e_d)$ whose sum/difference beat frequencies break reflection and pairing ambiguities across coordinates — followed by joint envelope-plus-wavevector interferometric phase locking and exact surrogate envelope rejection sampling.
