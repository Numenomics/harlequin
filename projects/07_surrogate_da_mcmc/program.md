# 07: Zero-Autodiff Surrogate & Delayed-Acceptance MCMC

You are researching **Zero-Autodiff Surrogate-Accelerated & Delayed-Acceptance MCMC** for black-box / gradient-free log-density oracles under a strict `<= 5,000` evaluation cap.

## Setup
- **Representation**: MCMC Stream (`harness.py` / `T2`)
- **Mutable file**: `surrogate_mcmc.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `rosenbrock_10d`, `eight_schools`, `german_credit`
  - Held-out: `student_t_10d`, `hier_logistic`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(min_ess / oracle_calls * 1000) - 0.5 * mean(swd)`
- **Hard Gate**:
  - **Zero autodiff calls** (`grad_count == 0`, `ZeroGradOracle` blocks `grad_log_prob` / `value_and_grad`)
  - Strictly `<= 5,000` oracle evaluations, SWD/moment bounds (`gate_asymptotic_exact`), wall-clock `< 20.0s`
- **Baseline**: Adaptive Random-Walk Metropolis (4 chains x 1,100 steps = 4,400 calls).

## Research Directions
- Build online local quadratic / GP / RBF surrogates from evaluated points to propose HMC/MALA-like surrogate trajectories with exact Delayed-Acceptance MH correction.
- Use covariance adaptation (AM / Haario) or differential evolution / affine-invariant ensemble proposals without any target gradients.
