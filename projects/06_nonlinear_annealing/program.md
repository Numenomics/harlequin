# 06: Nonlinear Annealing & Escorted SMC Bridges

You are researching **Nonlinear / Escorted Annealing Paths** (q-paths, Fisher-Rao / Wasserstein bridges, escorted Jarzynski transport) that minimize normalizing constant variance and particle degeneracy.

## Setup
- **Representation**: Weighted Particles (`harness.py` / `T2`)
- **Mutable file**: `bridge.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `gmm_4mode_10d`, `rosenbrock_10d`
  - Held-out: `student_t_10d`, `gmm_8mode_20d`

## Metric & Gates
- **Primary Metric** (higher is better): `mean(ess / M) - 0.5 * mean(std(log_Z)) - 0.2 * mean(swd)`
- **Hard Gate**:
  - Unbiased `log_Z` check across seeds (`check_unbiased_z`)
  - Normalized, finite weights (`check_normalized_weights`), zero NaNs, wall-clock `< 20.0s`
- **Baseline**: Standard geometric annealing SMC (`pi_t = pi_0^{1-t} pi_1^t`) with ESS-based temperature spacing and RWM rejuvenation.

## Research Directions
- Replace geometric paths with nonlinear / q-path / moment-matched Gaussian bridge schedules or escorted transport maps.
- Use MALA/HMC or affine-invariant stretch moves for rejuvenation without violating unbiased `log_Z` estimation.
