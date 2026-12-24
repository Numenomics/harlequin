# 107: Straggler-Proof Asynchronous Fleet Aggregation

You are researching **Straggler-Proof Asynchronous Fleet Aggregation** — simulating `W = 32` parallel workers where per-step wall-clock latency is **adversarially state-dependent** (evaluations in the tail `||theta|| > r_0` or a straggler mode take **20x longer** than the bulk). Aggregate completed draws within a simulated wall-clock budget `T_wall` with **zero survivorship bias**.

## Setup
- **Representation**: Weighted Particles (`T2` fleet aggregation)
- **Mutable file**: `async_straggler_pool.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `student_t_10d`, `gmm_4mode_10d`
  - Held-out: `eight_schools`, `rosenbrock_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(ess / simulated_wall_time) - 2.0 * mean(swd)`
- **Hard Gate**:
  - Zero survivorship bias: `gate_asymptotic_exact` (`swd <= 5.0`, `mean_err <= 3.0`) AND straggler-region tail probability error `<= 0.12`
  - Valid normalized weights, zero NaNs, budget cap (`<= 120,000` evals), wall-clock time `< 20.0s`
- **Baseline**: Synchronous barrier waiting for all 32 workers to complete the same number of steps (slow simulated wall-clock, zero bias). Note: naive asynchronous truncation at `T_wall` without renewal / held-time weighting fails the survivorship-bias gate!

## Research Directions
- **Anytime Monte Carlo / Held-Time Weighting**: Weight each state by its true continuous-time holding / renewal time (or sample the process at deterministic Poisson/clock inspection times) so slow tail states receive exact compensating weight without waiting for stragglers.
- **Asynchronous Coupling / Renewal Aggregation**: Run each worker independently up to `T_wall` and use exact completion-time importance weighting or unbiased renewal-epoch truncation.
- **Better Per-Step Proposal**: Combine asynchronous aggregation with HMC / preconditioned MALA to maximize `ess / simulated_wall_time`.
