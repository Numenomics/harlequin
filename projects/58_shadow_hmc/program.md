# 58: Shadow-Hamiltonian Compensated HMC

You are researching **Shadow-Hamiltonian Compensated HMC** (giant-step symplectic integrators / force-gradient splitting) for high-dimensional and ill-conditioned posteriors.

## Setup
- **Representation**: MCMC Stream (`harness_mcmc_stream.py` / `T2`)
- **Mutable file**: `shadow_hmc.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `ill_cond_gaussian_100d`, `eight_schools`
  - Held-out: `student_t_10d`, `hier_logistic`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess / grad_evals * 1000) - 0.5 * mean(swd)`
- **Hard Gate**:
  - Exact MH detailed balance (verified via `gate_asymptotic_exact` on SWD and moment error)
  - Zero NaNs/Infs, budget cap respected (`CountedTarget`), wall-clock time `< 20.0s`
- **Baseline**: Standard velocity-Verlet leapfrog HMC at a fixed aggressive step size.

## Research Directions
- Implement 4th-order or force-gradient symplectic integrators (Ruth/Forest-Ruth/Omelyan or Hessian-vector force-gradient steps via `jax.jvp`) to take giant step sizes with near-zero energy error.
- Use Shadow-Hamiltonian importance weighting or exact MH correction with the modified Hamiltonian `H_tilde` + momentum refreshment to preserve exact detailed balance.
