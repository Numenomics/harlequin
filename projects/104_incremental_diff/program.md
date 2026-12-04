# 104: Incremental "Git-Diff" Hot-Reload Inference

You are researching **Incremental "Git-Diff" Hot-Reload Inference** — given a sequence of realistic model edits `p_0 -> p_1 -> ... -> p_K` (prior swap, outlier removal, likelihood scale shift, dimension lift), reuse cached posterior state `(draws_prev, log_w_prev, meta_prev)` from `p_{t-1}` via PSIS reweighting, warm SMC bridge, or conditional dimension-lifting bridge to reach exact `p_t` with minimal cumulative gradient evaluations.

## Setup
- **Representation**: Sequential Session (`harness.py` / `T2`)
- **Mutable file**: `incremental_diff.py`
- **Immutable files**: `harness.py`, `sessions.py`, `ref_sessions.npz`, `shared/*`
- **Targets**:
  - Held-in: 6-edit Bayesian regression session (`init`, `likelihood_scale`, `drop_outliers`, `prior_swap`, `dim_lift`, `prior_scale`)
  - Held-out: 4-edit hierarchical Student-t regression session (`init`, `likelihood_swap`, `drop_outliers`, `dim_lift`)

## Metric & Gates
- **Primary Metric** (higher is better): `-(session_wall_sec + 0.5 * total_evals / 1000.0)`
- **Hard Gate**:
  - Zero stale-posterior bias: every edit `p_t` must pass `gate_asymptotic_exact(swd, mean_err, max_swd=1.0, max_moment_err=0.6)` against `p_t`'s ground truth
  - Zero NaNs/Infs, budget cap respected (`<= 50,000` evals per edit), wall-clock time `< 25.0s`
- **Baseline**: Cold-start HMC re-run from scratch on every edit.

## Research Directions
- On same-dimension edits, evaluate `log_p_t(draws_prev) - log_p_{t-1}(draws_prev)` and check Pareto `k_hat` (`shared.metrics.pareto_khat`) + `is_ess`.
- If `k_hat < 0.7` and `is_ess` is high, return PSIS-reweighted draws immediately (cost: `N` log-prob evals, zero warmup/MCMC!).
- If `k_hat >= 0.7`, use a short warm-started SMC / MALA / HMC bridge initialized at resampled `draws_prev` with cached step size and covariance.
- On `dim_lift` edits (`prev_dim < dim`), initialize new coordinates conditionally (e.g. Laplace/prior draw + 1-2 short HMC/MALA steps) instead of cold-starting all `dim` coordinates.
