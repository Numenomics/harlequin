# 84: Krylov-Magnus Exponential Symplectic HMC

You are researching **Krylov–Magnus Exponential Symplectic HMC** — integrating stiff local linear dynamics analytically via the matrix exponential `exp(dt * J_t)` computed in `O(d)` via Krylov/Lanczos Hessian-vector product (HVP) projections, explicitly stepping only the nonlinear residual, and wrapping the trajectory in exact Metropolis–Hastings detailed balance.

## Setup
- **Representation**: MCMC Stream (`harness_mcmc_stream.py` / `T2`)
- **Mutable file**: `krylov_magnus_hmc.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `ill_cond_gaussian_100d`, `neals_funnel_10d`, `rosenbrock_10d`
  - Held-out: `neals_funnel_20d`, `hier_logistic`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess / grad_evals * 1000) - 0.5 * mean(swd)`
- **Hard Gate**:
  - Exact MH detailed balance (verified via `gate_asymptotic_exact` on SWD and moment error + `gate_tunable_stability`)
  - Zero NaNs/Infs, budget cap respected (`CountedTarget`, `<= 150,000` evals), wall-clock time `< 25.0s`
- **Baseline**: Standard leapfrog HMC with diagonal mass-matrix and step-size adaptation during warmup.

## Research Directions
- Build a Krylov/Lanczos subspace of rank `m << d` (e.g., `m = 4..8`) using Hessian-vector products (`jax.jvp` of `grad_log_prob`) to capture stiff directions in `O(m)` evaluations.
- Split the Hamiltonian into stiff local harmonic part + nonlinear residual: integrate the harmonic part analytically via `expm(dt * J_t)` in the `m`-dimensional Krylov subspace and step the nonlinear residual explicitly (exponential/Magnus integrator).
- Maintain exact reversibility and volume preservation (or symmetric proposal Jacobian) for exact MH detailed balance.
