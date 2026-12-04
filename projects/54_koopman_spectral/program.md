# Research Program: 54_koopman_spectral

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/54_koopman_spectral/`.

## Objective
Implement Koopman-Operator Spectral Samplers: run a short burst of Langevin/HMC steps (`<= 1,000` gradient evals via `CountedTarget`), fit a finite-dimensional Koopman matrix `K` via Extended Dynamic Mode Decomposition (EDMD) over a dictionary of observables, extract the leading stationary eigenmode (`lambda ~ 1`), and construct a normalized proposal `(samples, log_q)` for exact importance-sampling polishing.

## Files & Rules
- **Mutable file**: `koopman_sampler.py` (implement `koopman_importance_sample(target, dim, n_samples, seed) -> (samples, log_q, log_q_fn)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{score} = \text{mean}\left(\frac{\text{is\_ess}}{M}\right) - 0.2 \cdot \text{mean}(\text{SWD}) - 0.1 \cdot \text{mean}(\min(\hat{k}, 2.0))$$
  evaluated separately on `held_in` (`rosenbrock_10d`, `gmm_4mode_10d`, `eight_schools`) and `held_out` (`student_t_10d`, `gmm_8mode_20d`).
- **Hard Gates**:
  - Strictly `<= 1,000` gradient/target calls during fitting (`CountedTarget`).
  - Exact normalized proposal density `log_q` (verified via `check_unbiased_z` on normalized targets).
  - Zero NaNs/Infs; normalized importance weights; wall-clock `<= 20.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Never bypass `CountedTarget` during proposal fitting.

## Concrete Mathematical Hypotheses to Explore
1. **EDMD Stationary Reweighting**: Fit `K` on transition pairs `(psi(x_t), psi(x_{t+1}))` using RBF/Gaussian-mixture or polynomial-feature dictionaries, extract the left/right eigenfunction for `lambda_1 ~ 1`, and reweight cluster centers into a multi-modal GMM + Student-t proposal.
2. **Metastable Mode Discovery via Sub-Dominant Eigenmodes**: Use the top `m` real Koopman eigenfunctions (`lambda_k` near 1) for spectral clustering (PCCA+ / k-means in eigenfunction space) to identify separated modes and fit per-mode local covariances.
3. **Score-Informed Dictionary**: Include `grad_log_prob(x_t)` (already returned by `value_and_grad`) in the EDMD dictionary to estimate local curvature and align anisotropic proposal components.
