# Research Program: 01_auto_bounding_pdmp

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/01_auto_bounding_pdmp/`.

## Objective
Design an adaptive local Poisson rate upper-bounder `propose_bound(target, theta, v, grad_theta)` for the Bouncy Particle Sampler (BPS) that maximizes Effective Sample Size per gradient evaluation while maintaining **zero** bound violations ($\lambda(t) \le \bar{\lambda}(t)$ at every thinning event).

## Files & Rules
- **Mutable file**: `bounder.py` (implement `propose_bound(target, theta, v, grad_theta) -> (t_max, a, b)`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{score} = \text{mean}\left(\frac{\text{min\_ess}}{\text{grad\_evals}} \times 1000\right)$$
  evaluated separately on `held_in` (`eight_schools`, `rosenbrock_10d`) and `held_out` (`student_t_10d`, `hier_logistic`).
- **Hard Gates**:
  - **ZERO bound violations** (`violations == 0` across all thinning events!).
  - Standardized `SWD <= 2.0` and `mean_err_sigma <= 0.6` against `shared/cache/targets/<name>.npz`.
  - No NaNs/Infs; `CountedTarget` calls `<= 120,000` per target; total wall-clock time `<= 45.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Never wrap `CountedTarget` calls in `jax.vmap` or bypass `CountedTarget`.

## Research Loop
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis.
2. **Edit**: Modify `bounder.py`.
3. **Run Harness**: Execute `uv run python harness.py`.
4. **Commit or Revert**:
   - If `held_in_score` improves and `gate_pass == True`, commit `bounder.py` and `results.tsv`.
   - If it regresses or fails a gate, `git checkout -- bounder.py`.
5. **Plateau Rule**: After 3 consecutive non-improving experiments, stop local tweaking and propose a structural algorithmic change.

## Concrete Mathematical Hypotheses to Explore
1. **Adaptive Window Length `t_max`**: The baseline uses a tiny fixed `T_WINDOW = 0.04` and probes `grad(theta + t_max * v)` on every segment. Increasing `t_max` when local curvature is small drastically reduces segment-end gradient calls!
2. **Directional Secant / Curvature Bound**: Instead of bounding `||grad_end - grad_theta||` (full norm), use the directional derivative `s(t) = -v . grad(theta + t v)` and a safety margin based on local second-order differences so `a + b*t` is much tighter (fewer rejected thinning events).
3. **Cached / Trajectory-History Lipschitz Estimation**: Maintain lightweight per-chain state (keyed by `id(target)`) of recent directional slopes `(s(t) - s(0)) / t` to predict `b` without needing a probe `grad_log_prob` call on every single segment!
4. **Negative-Slope / Downhill Exploitation**: When `s(0) = -v . grad_theta < 0` (moving uphill in log-prob), `lambda(t) = 0` for a finite distance before crossing zero; tight linear bounds with `a = 0` or small `a` avoid unnecessary thinning evaluations.
