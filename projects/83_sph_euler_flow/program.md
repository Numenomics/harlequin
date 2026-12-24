# Project 83: SPH Euler Flow (`sph_euler_flow.py`)

## Objective
Minimize `-mean(swd + var_cal_err)` on ill-conditioned targets using strictly `128` particles and `<= 300` gradient steps.

## Files
- **Mutable**: `sph_euler_flow.py` (`run_sph_euler_flow`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(swd + var_cal_err)`
- **Hard Gate**: Strictly `128` particles, `<= 300` gradient steps (`<= 38,400` grad evals), zero NaNs/energy blowup, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Standard SVGD (`128` particles, `120` steps) with median-heuristic RBF kernel.
- **Directions**: Smoothed Particle Hydrodynamics (SPH) Euler pressure-gradient flow, anisotropic/matrix-valued SVGD kernels, or underdamped Langevin + SPH repulsion.
