# Research Program: 35_rg_posterior_flows

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/35_rg_posterior_flows/`.

## Objective
Implement Renormalization-Group (RG) Posterior Flows: iteratively cluster strongly coupled variables, coarse-grain into effective "block-spin" super-variables until the top level is trivial, sample exact i.i.d., and invert the RG hierarchy with exact normalized `log_q(theta)` for exact importance weighting (`unbiased Z_hat`).

## Files & Rules
- **Mutable file**: `rg_flow.py` (implement `rg_importance_sample(target, dim, n_samples, seed) -> (samples, log_q, log_q_fn)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{score} = \text{mean}\left(\frac{\text{is\_ess}}{M}\right) - 0.1 \cdot \text{mean}(\min(\hat{k}, 2.0)) - 0.2 \cdot \text{mean}(\text{SWD})$$
  evaluated separately on `held_in` (`ill_cond_gaussian_100d`, `rosenbrock_10d`) and `held_out` (`neals_funnel_20d`, `phi4_chain_64d`).
- **Hard Gates**:
  - Exact normalized `log_q` verified via unbiased `log_Z` check (`check_unbiased_z` across 4 replicates, `true_log_z = 0.0`).
  - Zero NaNs/Infs; normalized importance weights; `CountedTarget` calls `<= 20,000` per replicate; wall-clock `<= 25.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Never bypass `CountedTarget`.

## Concrete Mathematical Hypotheses to Explore
1. **Hierarchical Block-Spin / Precision Clustering**: Estimate a sparse or low-rank local Hessian/precision matrix from gradient probes, group strongly coupled pairs `(i, j)` via greedy maximum-weight matching, and apply exact orthogonal/triangular Schur-complement coarse-graining `z_fine | z_coarse` with exact Jacobian `log|det J|`.
2. **Nonlinear RG Coarse-Graining (RealNVP / Quadratic Coupling)**: Within each RG level, use a lightweight conditional affine/quadratic map `x_fine = mu(x_coarse) + sigma(x_coarse) * eps` (with exact analytical log-det) to capture curved ridges like Rosenbrock and funnel geometries.
3. **Heavy-Tailed Top-Level Prior**: Replace the top-level Gaussian with a multivariate Student-t at the coarsest RG scale so tail weights remain bounded (`pareto_khat < 0.5`).
