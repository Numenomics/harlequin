# 106: Anytime "Progressive-JPEG" Posterior Streaming

You are researching **Anytime Progressive Posterior Streaming** — emitting a monotonic sequence of 4 calibrated posterior snapshots at fixed evaluation checkpoints (`evals = 250, 1000, 3000, 8000`) paired with live error certificates (`k_hat`, `ess`), reusing earlier evaluations via nested QMC / telescoping importance sampling so there is zero wasted compute.

## Setup
- **Representation**: Weighted Particles (`T2` progressive stream)
- **Mutable file**: `progressive_stream.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `gmm_4mode_10d`, `eight_schools`
  - Held-out: `student_t_10d`, `german_credit`

## Metric & Gates
- **Primary Metric** (higher is better): `-AUC_ET` (negative Area Under the SWD vs `log10(evals)` curve across the 4 checkpoints).
- **Hard Gate**:
  - Monotonic `evals_used <= checkpoint_budget` at every checkpoint
  - Valid normalized weights, zero NaNs, finite `ess`
  - Terminal `gate_asymptotic_exact` (`swd <= 10.0`, `mean_err <= 10.0`), wall-clock time `< 20.0s`
- **Baseline**: Independent Laplace Student-t Importance Sampling runs at each checkpoint without sample reuse.

## Research Directions
- **Multiple Importance Sampling (MIS) / Telescoping Reuse**: Keep all particles from earlier stages and combine them with newly adapted proposals using balance-heuristic MIS weights (`q_mix(theta) = sum_k (n_k / N) q_k(theta)`), giving zero wasted evaluations.
- **Nested QMC / Randomized Sobol**: Use randomized Sobol / Halton sequences that nest cleanly across `250 -> 1000 -> 3000 -> 8000` for `O(1/N)` error decay instead of `O(1/sqrt(N))`.
- **Adaptive Mixture Refinement**: Use early particles to fit a multi-modal or full-covariance proposal (e.g., GMM or Student-t mixture) for later stages.
