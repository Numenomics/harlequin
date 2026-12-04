# Research Program: 41_hyperbolic_geodesic

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/41_hyperbolic_geodesic/`.

## Objective
Sample challenging hierarchical funnel posteriors efficiently by warping Euclidean parameter space into hyperbolic geometry (Poincaré ball, Lorentz hyperboloid geodesics, or Riemannian/conformal metrics) with exact change-of-variables Jacobian and Metropolis-Hastings detailed balance.

## Files & Rules
- **Mutable file**: `hyperbolic_hmc.py` (implement `run_chain(target, dim, rng_key, n_warmup, n_samples)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{score} = \text{mean}\left(\frac{\text{min\_ess}}{\text{grad\_evals}} \times 1000\right) - 2.0 \cdot \text{mean}(\text{SWD}_{\text{std}})$$
  evaluated separately on `held_in` (`neals_funnel_10d`, `eight_schools`) and `held_out` (`neals_funnel_20d`, `horseshoe_regression`).
- **Hard Gates**:
  - Standardized `SWD <= 2.5` and `mean_err_sigma <= 1.0` against `shared/cache/targets/<name>.npz`.
  - No NaNs/Infs; output shape `(n_samples, dim)`.
  - Total `CountedTarget` evaluations `<= 120,000` per target; total wall-clock time `<= 30.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Never wrap `CountedTarget` calls in `jax.vmap` or bypass `CountedTarget`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `hyperbolic_hmc.py`.
3. **Run Harness**: Execute `uv run python harness.py`.
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `hyperbolic_hmc.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- hyperbolic_hmc.py`.
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local tweaking and propose a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Conformal Hyperbolic / Funnel-Warping Diffeomorphism**: A hierarchical funnel has local scale $\sigma(v) \approx \exp(v/2)$, which induces constant negative sectional curvature (a hyperbolic manifold). Map Euclidean $\theta$ to a Poincaré ball or warped coordinates $u = T(\theta)$ with exact $\log |\det J_T|$ so the transformed density is nearly isotropic, run HMC in $u$, and map back!
2. **Lorentz Hyperboloid Geodesic Integrator**: Parameterize the upper sheet of the hyperboloid $\mathbb{H}^D$ and integrate exact geodesic steps (exponential map) alternating with potential kicks, preserving volume on the manifold.
3. **Adaptive Riemannian / SoftAbs Metric HMC**: Estimate local curvature or gradient-norm-based conformal factor $\lambda(\theta)$ during warmup or via implicit midpoint / generalized leapfrog steps so step sizes automatically shrink in the funnel neck and expand in the mouth.
4. **Non-Centered / Reparameterized Warmup Learning**: Learn an invertible affine + radial/scale-coupling transformation during warmup (using only `target.value_and_grad` draws) to flatten hierarchical scale couplings before running fixed-metric HMC.
