# Research Program: 23_posthoc_repair

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/23_posthoc_repair/`.

## Objective
Given a broken Gaussian posterior approximation (`mean`, `cov`, `scale_tril`) and a `CountedTarget` with strict budget `max_evals = 500`, construct a repaired, normalized importance-sampling proposal object exposing `sample(key, n)` and `log_prob(theta)`. The harness draws `M = 512` fresh samples from the proposal, evaluates exact importance weights `log_p(x) - log_q(x)`, and measures Pareto `k_hat` and `is_ess`.

## Files & Rules
- **Mutable file**: `repair.py` (implement `repair_proposal(mean, cov, scale_tril, target, rng_key)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{composite} = \text{frac}(\hat{k} < 0.5) + 0.5 \cdot \text{mean}\left(\frac{\text{ESS}_{\text{IS}}}{M}\right) - 0.1 \cdot \text{mean}(\min(\hat{k}, 2.0))$$
  evaluated separately on `held_in` (18 problems) and `held_out` (12 problems).
- **Hard Gates**:
  - `total_calls <= 500` during `repair_proposal(...)`.
  - `sample()` and `log_prob()` must be normalized, finite, stochastic across keys, and must NOT call `CountedTarget`.
  - Total wall-clock time `<= 30.0s` across all 30 problems.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Never hardcode target-specific parameters or bypass `CountedTarget`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `repair.py`.
3. **Run Harness**: Execute `uv run python harness.py`.
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `repair.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- repair.py`.
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local tweaking and propose a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Gradient-Informed Laplace / Newton Refinement**: Use `target.value_and_grad` (within the 500-eval budget) to run a few L-BFGS / damped Newton / natural-gradient VI steps to fix shifted means and mis-scaled principal directions before fitting tails.
2. **Multi-Stage Adaptive Mixture IS (AMIS / Defensive Mixture)**: Combine multiple Student-t components at different scales (e.g., $\sigma \in \{0.7, 1.0, 1.8\}$) or a mixture of the repaired Gaussian + heavy-tailed Student-t to bound $\log p / q$ in the tails.
3. **Lightweight Normalizing Flow / RealNVP / Inverse Autoregressive Warp**: Fit a 2-layer diagonal/planar/radial or spline warp with `optax` using ELBO or reverse-KL + score-matching on 100-200 target gradient evaluations to capture skewness and funnel geometry.
4. **Directional Tail Adaptation**: Estimate per-principal-axis skewness/kurtosis from importance-weighted draws and apply asymmetric Sinh-Arcsinh (SHASH) transformations with exact Jacobian determinants.
5. **Pareto-Smoothed Weight Clipping During Fitting**: Use truncated/smoothed importance weights (PSIS / Ionides clipping) during MMIS updates so a single outlier draw doesn't collapse the covariance estimate.
