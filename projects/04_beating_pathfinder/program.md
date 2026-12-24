# 04: Beating Pathfinder (Fast Tractable Proposals)

You are researching **Fast Quasi-Newton / Warped Variational Proposals** that achieve low Pareto `k_hat (< 0.7)` and high IS-ESS in `< 10s` per model.

## Setup
- **Representation**: Tractable Density (`harness.py` / `T2`)
- **Mutable file**: `warper.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `neals_funnel_10d`, `eight_schools`
  - Held-out: `student_t_10d`, `horseshoe_regression`

## Metric & Gates
- **Primary Metric** (higher is better): `frac(k_hat < 0.7) + 0.3 * mean(ess / M) - 0.2 * mean(swd)`
- **Hard Gate**:
  - Valid normalized `log_q` consistent with `log_q_fn(samples)`
  - Zero NaNs/Infs, wall-clock `<= 10.0s` per model (`< 20.0s` total)
- **Baseline**: Single-path L-BFGS-B mode finding + local diagonal Gaussian + PSIS.

## Research Directions
- Multi-path Pathfinder (L-BFGS inverse Hessian approximations along optimization trajectories + mixture weights).
- Student-t / heavy-tailed or normalizing-flow warpings around the L-BFGS trajectory to tame `k_hat` on funnels and heavy-tailed targets.
