# Research Program: 14_subposterior_fusion

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/14_subposterior_fusion/`.

## Objective
Given `K` pre-sampled shard subposterior draw arrays `shards` of shape `(K, N_s, D)`, fuse them into `N_out = 2000` draws representing the full-data product posterior $p(\theta \mid D) \propto \prod_k p_k(\theta \mid D_k)$.

## Files & Rules
- **Mutable file**: `fusion.py` (implement `fuse_subposteriors(shards, n_out=2000)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{composite} = -(\text{SWD} + 0.5 \cdot \text{TailQuantileError}_{5,95})$$
  against the full-data reference draws in `shared/cache/p14_fusion/`, evaluated separately on `held_in` (3 problems) and `held_out` (3 problems).
- **Hard Gates**:
  - Output shape `(2000, D)`.
  - No NaNs or Infs.
  - Total wall-clock time `<= 10.0s` across all 6 problems.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `fusion.py`.
3. **Run Harness**: Execute `uv run python harness.py`.
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `fusion.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- fusion.py`.
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local tweaking and propose a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Semiparametric / Kernel Density Product Fusion (Neiswanger et al. 2014)**: Model each shard as a Gaussian KDE (or Student-t KDE) and sample from the exact product of shard KDEs via independent/Gibbs/MCMC sampling over mixture components.
2. **Weierstrass Rejection / Importance Sampling (Wang & Dunson 2013)**: Use a Laplace/Gaussian consensus proposal and refine/reweight or run Langevin/MALA on the smoothed sum of shard log-KDEs (or log-spline densities) to capture skewness and heavy tails.
3. **Nonparametric Skewed / Normalizing-Flow Shard Density Fitting**: Fit a lightweight per-shard parametric-plus-skew (e.g. Sinh-Arcsinh / RealNVP / diagonal-spline) density to each shard's 2,000 draws, then sample from the exact product $\sum_k \log \hat{p}_k(\theta)$ with NUTS/HMC or Laplace-preconditioned MALA!
4. **Wasserstein Barycenter / Optimal Transport Debiasing**: Note that Gaussian Consensus MC underestimates skewness and heavy tails when $K$ is large (e.g. $K=32$); compare shard-level quantile / copula fusion or shrinkage-adjusted precision weighting.
