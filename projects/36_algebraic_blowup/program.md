# Research Program: 36_algebraic_blowup

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/36_algebraic_blowup/`.

## Objective
Sample singular and degenerate posteriors (models with degenerate Fisher Information, ridge symmetries `u * v = const`, or algebraic cusp singularities `x^2 - y^3 = 0`) by detecting degenerate directions online and applying local birational / coordinate blow-up transforms with exact Jacobian corrections and exact Metropolis-Hastings detailed balance.

## Files & Rules
- **Mutable file**: `blowup_sampler.py` (implement `sample_singular_posterior(target, dim, n_chains, n_samples, seed, init_scale=1.0) -> np.ndarray`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{score} = \text{mean}\left(\frac{\text{min\_ess}_{\text{inv}}}{\text{grad\_evals}} \times 1000\right) - 2.0 \cdot \text{mean}(\text{SWD}_{\text{inv}})$$
  evaluated separately on `held_in` (`bilinear_1d`, `cusp_ridge_2d`) and `held_out` (`rank1_bilinear_2x2`, `singular_2mode_mix`).
- **Hard Gates**:
  - Standardized invariant `SWD <= 0.65` against reference draws.
  - Zero NaNs/Infs; `CountedTarget` calls `<= 120,000` per target; wall-clock `<= 25.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Never bypass `CountedTarget`.

## Concrete Mathematical Hypotheses to Explore
1. **Online Local Hessian / Gradient-Outer-Product SVD**: Detect near-null directions and hyperbolic saddle directions `(u, v)` online from recent gradient differences, and apply local log-polar / hyperbolic blow-up coordinates `(p = u*v, q = 0.5*log((u^2 + eps)/(v^2 + eps)))` with exact `|det J|`.
2. **Symmetric Mode-Jumping / Sign-Flip Involutions**: Pair continuous blow-up HMC/MALA moves with exact involutive MH moves (e.g., `(u, v) -> (-u, -v)` or local reflection across detected ridge axes) to eliminate mode-trapping.
3. **Curvature-Preconditioned Blow-Up HMC**: Precondition leapfrog steps in the blown-up chart so step sizes remain large along flat ridges while resolving sharp transverse curvature near cusps.
