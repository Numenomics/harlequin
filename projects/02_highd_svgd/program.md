# 02: High-Dimensional SVGD Interaction Kernels

You are researching **High-Dimensional Stein Variational Gradient Descent (SVGD)** kernels that overcome variance collapse in 10D–50D posteriors.

## Setup
- **Representation**: MCMC Stream / Particle Cloud (`harness.py` / `T3`)
- **Mutable file**: `interaction.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `neals_funnel_10d`, `neals_funnel_50d`
  - Held-out: `neals_funnel_20d`, `student_t_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `-(mean(swd) + mean(var_cal_err))`
- **Hard Gate**:
  - `compute_kernel(particles)` must be symmetric and positive semi-definite (min eigenvalue >= `-1e-6`)
  - Strictly `64` particles, zero NaNs/Infs, wall-clock `< 20.0s`
- **Baseline**: Standard RBF-kernel SVGD with median heuristic and AdaGrad (64 particles, 250 steps).

## Research Directions
- Implement Matrix-Valued / Anisotropic / Preconditioned SVGD kernels (e.g., Wang et al. 2019) or Sliced / Message-Passing SVGD (Zhuo et al. 2018) to prevent variance collapse in 50D.
- Use Fisher / Hessian-informed metric scaling or projected low-rank kernels while preserving PSD guarantees.
