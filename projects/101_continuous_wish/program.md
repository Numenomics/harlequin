# 101: Continuous WISH (Differentiable Fourier-Parity Hashing)

You are researching **Continuous WISH** (Weighted-Integrals-And-Sums-By-Hashing) on `[0, 1]^d` multimodal analytical-evidence targets.

## Setup
- **Representation**: Weighted Particles (`harness_weighted_particles.py` / `T2`)
- **Mutable file**: `continuous_wish.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `unit_cube_gmm_4d_4mode`, `unit_cube_gaussian_6d`
  - Held-out: `unit_cube_gmm_4d_6mode`, `unit_cube_aniso_gaussian_8d`

## Metric & Gates
- **Primary Metric** (higher is better): `-(mean(|log_Z_hat - log_Z_true|) + mean(swd))`
- **Hard Gate**:
  - `draws` strictly in `[0, 1]^d`, zero NaNs/Infs
  - Bounded evidence error `|log_Z_hat - log_Z_true| <= 2.5`
  - Valid posterior draws (`gate_asymptotic_exact`)
  - Wall-clock time `< 20.0s`
- **Baseline**: Serial/uniform Nested Sampling on `[0, 1]^d` inside the same evaluation budget.

## Research Directions
- Replace serial Nested Sampling with Continuous WISH using differentiable Fourier-parity / soft-XOR hashing constraints on `[0, 1]^d` that halve the active volume per hash bit.
- Use `jax.value_and_grad` + L-BFGS / Adam + multi-start Langevin/HMC inside soft-parity cells to estimate mode weights and draw posterior samples.
