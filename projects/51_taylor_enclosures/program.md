# Research Program: 51_taylor_enclosures

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for `projects/51_taylor_enclosures/`.

## Objective
Compute rigorous, 100% certified interval / Taylor-model enclosures of posterior expectations (`log Z`, `E[theta_i]`, `Var[theta_i]`) on 2D–6D smooth non-Gaussian posteriors using adaptive domain subdivision and interval/Taylor arithmetic bounds.

## Files & Rules
- **Mutable file**: `taylor_enclosure.py` (implement `enclose_posterior(target, seed=0) -> dict`).
- **Immutable files**: `harness.py`, everything under `shared/`. NEVER modify them.
- **Run command**:
  ```bash
  uv run python harness.py --status keep --desc "short description"
  ```
- **Metric (higher is better)**:
  $$\text{score} = -\text{mean}(\text{interval\_width})$$
  evaluated separately on `held_in` (`banana_2d`, `bimodal_quartic_3d`) and `held_out` (`logistic_2d`, `coupled_6d`).
- **Hard Gates**:
  - **100% certified containment**: every returned `[lo, hi]` for `log_z`, `mean[d]`, and `var[d]` must contain the ground-truth value across all held-in and held-out targets.
  - Zero NaNs/Infs; box evaluation budget `<= 60,000` per target; wall-clock `<= 20.0s`.
- **Anti-Gaming & Split Discipline**:
  - Iterate and tune **only** using `held_in_score`. Do not tune on `held_out`.
  - Use only `target.eval_interval`, `target.eval_grad_interval`, and `target.eval_point`.

## Concrete Mathematical Hypotheses to Explore
1. **Adaptive Branch-and-Bound Subdivision**: Maintain a priority queue of boxes ordered by `vol * (exp(lp_hi - shift) - exp(lp_lo - shift))` and bisect the worst box along its widest or highest-slope coordinate.
2. **Mean-Value / First-Order Taylor Enclosure**: Use `target.eval_point(center)` and `target.eval_grad_interval(lo, hi)` to intersect the raw interval bound with `lp(c) + grad_iv . (x - c)`, shrinking box error from `O(h)` to `O(h^2)`.
3. **Exact Analytical Exponential-Linear Integration**: Integrate `exp(lp(c) + g(c) . (x - c))` analytically over each sub-box `[lo, hi]` and multiply by the rigorous remainder enclosure `exp([(grad_iv - g(c)) . (x - c)])` for tight `O(h^2)` moment and `log_Z` bounds.
