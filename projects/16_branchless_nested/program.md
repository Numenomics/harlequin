# Research Program: 16_branchless_nested

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/16_branchless_nested/`.

## Objective
Design a fixed-step, branchless, vectorized constrained MCMC kernel (`evolve_particles`) that mixes rapidly inside hard likelihood contours $L(\theta) > L^*$ for Nested Sampling across a batch of $N_{\text{live}}$ particles simultaneously.

## Files & Rules
- **Mutable file**: `constrained_kernel.py` (implement `evolve_particles(particles, log_lik_vals, log_prior_fn, log_lik_fn, log_l_star, step_scale, n_steps, rng_key)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{score} = -\left(\text{mean}|\widehat{\log Z} - \log Z_{\text{true}}| + \text{mean}(\text{SWD})\right)$$
  evaluated separately on `held_in` (`gauss_6d`, `gmm_4mode_4d`, `rosenbrock_4d`) and `held_out` (`aniso_gauss_8d`, `gmm_6mode_4d`).
- **Hard Gates**:
  - `mean(|log_Z_hat - log_Z_true|) <= 1.5` on both splits.
  - Zero NaNs/Infs; strict likelihood contour invariance (`L(theta) > L_star` for all returned particles).
  - Fixed-step, branchless, vectorized `jax.jit` kernel (no variable-length Python `while` loops).
  - Total wall-clock time `<= 25.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `constrained_kernel.py`.
3. **Run Harness**: Execute `uv run python harness.py`.
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `constrained_kernel.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- constrained_kernel.py`.
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local tweaking and propose a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Ensemble Differential Evolution (DE-MC / Stretch Move)**: Use pairs of live particles `(p_a, p_b)` from the current `N_live` batch to propose correlated moves `p + gamma * (p_a - p_b)`! This automatically adapts to anisotropy, curved bananas, and multimodal separated islands without needing covariance estimation.
2. **Ensemble Preconditioned Slice / Hit-and-Run**: Compute the empirical covariance (or Cholesky factor) of the `N_live` particles inside the contour and run whitened proposals or fixed-budget bisection/over-relaxed hit-and-run along random whitened directions.
3. **Billiard / Reflective Hamiltonian Dynamics (Galilean Monte Carlo)**: Use `jax.grad(log_lik_fn)` at boundary crossings to reflect velocity off the iso-likelihood surface `L(theta) = L_star` in a fixed number of branchless steps!
4. **Vectorized Preconditioned Random-Walk / MALA on Prior**: Combine empirical live-particle covariance preconditioning with prior-gradient-informed proposals (MALA / pCN) and contour rejection.
