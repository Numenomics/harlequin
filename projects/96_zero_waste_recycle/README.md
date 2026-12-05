# 96 · Zero-waste warmup and rejected-trajectory recycling

A post-processor that turns a raw HMC trace into weighted particles by Rao-Blackwellizing rejected proposals and recycling the verified stationary tail of warmup.

| | |
| :--- | :--- |
| Output | Weighted particles, no $\log Z$ (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Score -0.172 held-in / -0.073 held-out (baseline -0.231 / -0.082) |
| Score | Minus the mean over targets of moment MSE + quantile MSE, higher is better |

## The idea

Standard MCMC estimators discard warmup draws and rejected proposals. `recycle_trace` in `zero_waste_recycle.py` takes `(warmup_draws, post_draws, proposed_draws, accept_probs, log_p_vals)` and applies two variance-reduction mechanisms without introducing early-warmup bias.

First, for every post-warmup transition $t$, Rao-Blackwellized Metropolis-Hastings replaces the realized state $X_{t+1}$ with the two-point mixture placing weight $\alpha_t$ on `proposed_draws[:, t]` and weight $1 - \alpha_t$ on the preceding state `prev[:, t]` (where `prev[:, 0] = warmup_draws[:, -1]` and `prev[:, 1:] = post_draws[:, :-1]`). Because $\mathbb{E}[f(X_{t+1}) \mid X_t, X_{\text{prop}}] = \alpha_t f(X_{\text{prop}}) + (1 - \alpha_t) f(X_t)$, this estimator has the exact same stationary expectation as the raw post-warmup chain and strictly lower variance.

Second, `_stationary_warmup_cutoff` extracts a stationary tail `warmup_draws[:, k*:, :]` with $k^* \ge \lfloor N_{\text{warm}} / 4 \rfloor$. It checks every non-overlapping block from $k^*$ onward and the full tail against `post_draws` using pooled two-sample Geweke mean and log-variance z-scores, and checks that concatenating the tail with `post_draws` does not degrade split-$\hat R$. Only the verified stationary tail is added with unit weights before normalizing all weights to sum to 1. If no suffix passes, warmup is omitted and the estimator uses RB-MH recycling alone.

## Tricks

- `_geweke_discrepancy` deflates sample sizes by `_ACT_INFLATION = 4.0` to account for chain autocorrelation before computing per-coordinate mean and log-variance z-scores.
- Testing individual blocks of length `max(8, n_warm // 8)` in addition to the full suffix prevents a long stationary tail from masking a biased early transient.
- Cutoff thresholds are `_BLOCK_MEAN_Z = 2.2`, `_BLOCK_VAR_Z = 3.0`, `_TAIL_MEAN_Z = 2.0`, `_TAIL_VAR_Z = 2.8`, and split-$\hat R$ at most `max(1.08, rhat_post + 0.03)`.
- On the benchmark traces (80 warmup steps per chain), `_stationary_warmup_cutoff` selects `k* = 20` on `skew_banana_2d`, `k* = 30` on `corr_gaussian_6d`, `k* = 60` on `student_t_5d`, and `None` on `corr_gaussian_10d`.
- Acceptance probabilities are clipped to `[0, 1]` so all particle weights stay non-negative.

## Guarantees

| | |
| :--- | :--- |
| In theory | The RB-MH component is exact for any stationary Metropolis-Hastings chain and strictly reduces variance. Adding a stationary warmup tail reduces variance further, with bias bounded by how accurately the stationarity test excludes transient states. |
| Where it can break | On short traces or slowly mixing chains, finite-sample Geweke and split-$\hat R$ checks can either admit weakly biased tail draws or conservatively reject stationary warmup draws. If the HMC chain has not converged by the end of warmup, both the baseline and the recycler inherit post-warmup bias. |
| What the harness checks | Finite particles and weights, weights non-negative and summing to 1. Per target, moment MSE at most 0.35 and quantile MSE at most 0.25. Total wall time at most 10 s. |
| Measured | Held-in: moment MSE 0.1397, quantile MSE 0.0327 (score -0.172). Held-out: moment MSE 0.0506, quantile MSE 0.0223 (score -0.073). Wall 0.25 s. |

## Good to know

- The harness generates one fixed HMC trace per target (4 chains, 80 warmup steps, 120 post-warmup steps, 5 leapfrog steps) starting off-center at $\mathcal{N}(2.5, 0.4^2)$ per coordinate.
- Across 20 independent trace seeds, `recycle_trace` lowers mean moment+quantile MSE relative to the post-warmup baseline on all four targets (`skew_banana_2d`: 0.283 vs 0.320, `corr_gaussian_6d`: 0.031 vs 0.039, `student_t_5d`: 0.124 vs 0.154, `corr_gaussian_10d`: 0.092 vs 0.102).
- `log_p_vals` stores $\log p$ only at the accepted state, not at the proposal, and `recycle_trace` has no target oracle. Full MBAR reweighting across proposals is not possible from this trace interface alone.
- Zero target evaluations are needed; the method is a pure post-hoc trace processor.

## Files

- `zero_waste_recycle.py`: the RB-MH and stationary-warmup-tail recycler.
- `harness.py`: the targets, HMC trace generator, gates, and scoring. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
