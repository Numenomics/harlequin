# 11: O(d) Riemannian Metric HMC

You are researching **O(d) Position-Dependent Metric HMC** (Monge, SoftAbs-diagonal, Fisher-diagonal, or explicit-integrator RMHMC) on funnels and stiff high-dimensional targets.

## Setup
- **Representation**: MCMC Stream (`harness.py` / `T2`)
- **Mutable file**: `metric.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `neals_funnel_10d`, `rosenbrock_10d`, `ill_cond_gaussian_100d`
  - Held-out: `neals_funnel_20d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess / grad_evals * 1000) - 0.5 * mean(swd)`
- **Hard Gate**:
  - Exact MH detailed balance (`gate_asymptotic_exact` on SWD and moment bounds)
  - O(d) scaling, zero NaNs, wall-clock `< 15.0s`
- **Baseline**: Diagonal preconditioned Euclidean HMC with warmup variance adaptation.

## Research Directions
- Implement O(d) Monge metric `G(x) = I + alpha^2 grad(log p) grad(log p)^T` (Sherman-Morrison inverse in O(d)) or diagonal SoftAbs/Fisher-score position-dependent metrics.
- Use explicit generalized leapfrog / implicit midpoint with 2 fixed-point iterations while preserving exact reversibility and volume preservation in MH.
