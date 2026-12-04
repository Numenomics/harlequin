# bayes-autoresearch

Autonomous Bayesian inference research monorepo using JAX, BlackJAX, and `uv`.

## Architecture

- **`shared/`** *(Immutable)*:
  - `shared/__init__.py`: Enforces `jax_enable_x64=True` and provides `get_cache_dir()` which resolves to the main repository's `shared/cache/` across all `git worktree` checkouts via `git rev-parse --git-common-dir`.
  - `shared/targets.py`: Held-in and held-out benchmark log-densities (analytical, hierarchical, and regression targets).
  - `shared/metrics.py`: Sliced Wasserstein Distance (SWD), Energy Distance, RBF MMD, split-ESS (`min_ess`), PSIS Pareto `k_hat`, Importance Sampling ESS, and mode-weight TVD.
  - `shared/gates.py`: `CountedTarget` (JIT-safe evaluation counter via `io_callback`), `BudgetExceededError`, `run_with_timeout`, and statistical validation helpers.
  - `shared/cache/`: Pre-computed reference posteriors and Wave 1 benchmark artifacts (gitignored).
- **`templates/`**:
  - `program.md`: Standard autonomous research loop instructions (hypothesis -> edit -> run harness -> commit/revert, plateau rule).
  - `harness_template.py`: Timeout and `results.tsv` logging wrapper.
- **`scripts/`**:
  - `build_cache.py`: Generates all reference draws and Wave 1 benchmark caches on CPU.
  - `launch_worktree.sh`: Creates an isolated `git worktree` that shares `shared/cache/`.
- **`projects/`**: Individual research projects (each typically developed in its own `git worktree`).

## Quickstart

```bash
# Install dependencies
uv sync

# Build reference cache (CPU)
uv run python scripts/build_cache.py

# Launch an isolated research worktree
./scripts/launch_worktree.sh exp/my-project
```
