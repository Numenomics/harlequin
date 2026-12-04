# 102: BayesSort (Adaptive Escalation-Cascade Router)

You are researching **BayesSort**, a 3-stage adaptive escalation-cascade router inspired by Timsort for mixed-regime Bayesian inference portfolios.

## Setup
- **Representation**: Weighted Particles / Mixed-Regime Portfolio (`harness_weighted_particles.py` / `T2`)
- **Mutable file**: `timsort_router.py`
- **Immutable files**: `harness.py`, `primitives.py`, `shared/*`
- **Portfolio**: 10 held-in + 6 held-out models mirroring 60% unimodal / 20% skewed-heavy-tailed / 10% stiff-funnel / 10% multimodal.
- **Anti-gaming guards**:
  - `MeteredTarget` exposes only `dim`, `log_prob`, `grad_log_prob`, `value_and_grad` (zero model-ID leakage).
  - `ExecToken` enforces single-use stage-boundary independence (no adaptive-bias leakage).

## Metric & Gates
- **Primary Metric** (higher is better): `-J_portfolio = -sum_m(wall_sec(m) + 0.5 * total_evals(m) / 1000.0)`
- **Zero Silent-Failure Gate**:
  - Every model in held-in and held-out must pass `swd <= 1.5`
  - Multimodal models must pass `mode_weight_tvd <= 0.15`
  - Total wall-clock time `<= 60.0s`
- **Baseline**: Conservative Stage-3 router (scouts basins in Stage 1, always escalates to Stage 3 HMC/SMC).

## Research Directions
- **Stage 1 Early Exit**: On unimodal targets where `prim_scout_lbfgs` finds 1 basin, run `prim_pathfinder_is` and audit with `prim_stein_audit` + `k_hat < 0.7`; exit immediately without paying HMC/SMC cost!
- **Stage 2 Tail Repair**: When `k_hat >= 0.7` on skewed/heavy-tailed targets, escalate to `prim_tail_repair` and re-audit `k_hat` + KSD before paying Stage 3 cost.
- **Stage 3 Escalation**: Escalate only genuinely stiff/funnel or multimodal targets to `prim_geom_hmc` / `prim_global_smc`.
