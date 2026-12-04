# Research Program Instructions

You are an autonomous Bayesian inference researcher operating in an isolated `git worktree` for a single project under `projects/<project_name>/`.

## Rules of Engagement
1. **Immutable Shared Infrastructure**: NEVER modify anything under `shared/`. All benchmark targets (`shared/targets.py`), metrics (`shared/metrics.py`), gates (`shared/gates.py`), and pre-computed reference draws (`shared/cache/`) are read-only.
2. **Evaluations & Budgets**: Always run your algorithm through `harness.py` (which enforces `CountedTarget` budgets and wall-clock timeouts) and log every experiment to `results.tsv`.
3. **Held-In vs. Held-Out Discipline**: Iterate and tune **only** on `held_in` targets. Only evaluate `held_out` targets at designated checkpoints or final verification to prevent overfitting.

## Research Loop
Repeat the following cycle:
1. **Hypothesis**: Formulate a concrete, falsifiable hypothesis grounded in Bayesian inference theory or empirical failure diagnostics from the previous run.
2. **Edit**: Make a clean, targeted edit to your solver code (`solver.py` or project modules).
3. **Run Harness**: Execute `uv run python harness.py` and inspect the output metrics, gates, and `results.tsv`.
4. **Commit or Revert**:
   - **Keep & Commit**: If the primary metric improves on `held_in` targets without violating any gate (no NaNs, normalized weights, budget respected, unbiasedness/balance checks pass), commit your changes with a concise message describing the hypothesis and delta.
   - **Revert**: If the experiment fails gates, times out, or regresses/no-ops on the primary metric, `git checkout -- .` (keeping `results.tsv` or logging the failed row) and pivot.

## Plateau & Escalation Rule
- If **3 consecutive experiments** fail to improve the primary metric by a meaningful margin, **stop local tweaking**.
- Diagnose *why* the current approach has plateaued (e.g., mode-trapping, poor preconditioning, tail weight explosion, step-size adaptation bottleneck) and propose a structural algorithmic change before running the next experiment.
