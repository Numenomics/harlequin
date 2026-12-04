# Research Program: 19_posterior_distillation

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/19_posterior_distillation/`.

## Objective
Given a raw 20,000-draw MCMC chain `samples` of shape `(20000, D)` (and optional `log_prob` of shape `(20000,)`), compress it into `M = 50` weighted super-particles `(particles, weights)` with `particles.shape == (50, D)` and `weights.shape == (50,)`.

## Files & Rules
- **Mutable file**: `distill.py` (implement `distill_posterior(samples, log_prob=None)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{composite} = -(\text{WeightedSWD} + \text{TailQuantileError}_{5,95} + \text{MeanVarError})$$
  evaluated separately on `held_in` (12 chains) and `held_out` (8 chains).
- **Hard Gates**:
  - `particles.shape == (50, D)`, `weights.shape == (50,)`.
  - `weights >= 0` and `abs(sum(weights) - 1.0) < 1e-6`.
  - No NaNs or Infs in `particles` or `weights`.
  - Per-chain runtime `<= 1.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `distill.py`.
3. **Run Harness**: Execute `uv run python harness.py`.
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `distill.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- distill.py`.
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local tweaking and propose a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Kernel Herding / MMD Compression (Weighted)**: Subsample a candidate pool (e.g., 1,000 stratified draws), select 50 particles greedily via Kernel Herding (or Frank-Wolfe in RKHS with standardized/whitened RBF or Energy kernel), and solve the convex QP/simplex-projected least-squares for optimal non-negative weights summing to 1.
2. **K-Means++ / Wasserstein Coreset + Optimal Reweighting**: Partition standardized draws into 50 Voronoi cells via fast mini-batch k-means (or bisecting k-means), use cluster centroids/medoids as particles and cluster masses as initial weights, then refine weights via moment + quantile matching.
3. **Moment- & Quantile-Matching Weight Optimization**: Given 50 well-spread particles (e.g., stratified by radial distance + principal components), optimize `weights` on the simplex via `optax` / projected gradient to match the full chain's mean, diagonal variance, and 5%/95% marginal quantiles.
4. **Principal-Axis & Tail Stratification**: Allocate particles explicitly across radial shells (core + 5%/95% tail shells) in whitened space so tail quantiles are accurately represented without sacrificing bulk Wasserstein distance.
