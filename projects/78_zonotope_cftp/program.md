# 78: Tier-3 Set-Valued Contractive Coupling From The Past (Zonotope CFTP)

Implement **Set-Valued Contractive CFTP**, propagating a convex bounding set (zonotope / ellipsoid / affine form) enclosing the typical set backwards from `-T` to `0` through a contractive coupled Langevin/proximal operator; once contracted below threshold radius, perform coalescence to emit approximate epsilon-coalescent draws.

## Setup
- **Representation**: Independent Draws (`T3` tunable-bias epsilon-coalescent draws + set-containment soundness)
- **Mutable file**: `zonotope_cftp.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rot_gauss_4d`, `rot_gauss_8d`, `ridge_logistic_4d`
  - Held-out: `aniso_gauss_6d`, `quartic_gauss_6d`

## Metric & Gates
- **Primary Metric** (higher is better): `-mean(log1p(mean_horizon_T)) - 2.0 * mean(swd)`
- **Hard Gate**:
  - Verified set-containment soundness (random test points inside `B_{-T}` map strictly inside `B_0` under `step_operator`)
  - `gate_t0_finite_unbiased` mean-consistency check (`tol_sigma=3.5` across 8 seeds) and `swd <= 1.5`
  - Zero NaNs, budget cap (`<= 250,000` evals), wall-clock time `< 20.0s`
- **Baseline**: Conservative L2-ball CFTP using a small-step contractive Langevin operator.

## Research Directions
- **Preconditioned Ellipsoidal / Zonotope Propagation**: Use a local Hessian preconditioner `M` to equalize contraction rates across anisotropic axes, shrinking `E[T]` from hundreds of steps to tens.
- **Tight Affine Arithmetic**: Track correlated generator terms instead of worst-case isotropic L2 bounds so the enclosing zonotope contracts much faster.
- **Maximal Coupling Coalescence**: Once the set diameter is below a moderate radius (not tiny `0.05`), attempt maximal-coupling reflection/overlap coalescence to terminate early!
