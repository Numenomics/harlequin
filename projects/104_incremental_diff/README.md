# 104 · Incremental hot-reload inference

Incremental Bayesian inference across a sequence of model edits that carries exact cumulative importance weights across PSIS steps, falls back to a short warm HMC bridge when overlap drops, and resamples carried coordinates before lifting to higher dimensions.

| | |
| :--- | :--- |
| Output | Weighted particles per edit (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -7.19 held-in / -6.06 held-out, baseline -14.83 / -10.12 |
| Score | Minus the cumulative session cost, wall seconds plus $0.5 \times$ metered evaluations$/1000$ over all edits, higher is better |

## The idea

Incremental build systems such as Bazel and rustc's Salsa reuse cached artifacts across small code edits. Across an iterative modeling session (swapping a Normal prior for a Student-t, dropping outliers, or adding predictors), most of the posterior stays close to the previous revision, so restarting MCMC from scratch repeats work.

`run_session` in `incremental_diff.py` maintains 108 particles, their cached log-densities `logp`, and their cumulative importance log-weights `log_w`. On the first model it runs 14 HMC transitions (3 leapfrog steps each, step size 0.11). On a same-dimension edit it evaluates `lp_new` for every cached particle and updates `log_w_new = log_w + (lp_new - logp)` so consecutive PSIS edits track the exact ratio $p_t / q_{\text{base}}$ without stale-posterior drift. If Pareto $\hat k < 0.7$ and IS ESS is at least 20% of `N_CHAINS`, it returns the cached particles with `log_w_new` at zero MCMC cost. Otherwise it systematically resamples by `log_w_new`, runs 4 HMC bridge transitions on $p_t$, and resets `log_w` to zero. On a dimension lift it first resamples any nonzero `log_w` so carried coordinates follow $p_{t-1}$ with their cached `base_logp`, proposes fresh $\mathcal N(0, 1.5^2)$ coordinates for the new dimensions, weights every lifted particle by $\log p_t(x, u) - \log p_{t-1}(x) - \log q_{\text{lift}}(u)$, systematically resamples to $p_t$, runs 7 HMC lift transitions, and resets `log_w` to zero.

## Tricks

- One compiled XLA kernel serves the whole session: `lax.switch` selects the edit target and `lax.cond` inside a fixed-length `lax.scan` selects the active step count (0 for a PSIS sweep, 4 for a bridge, 7 for a lift, 14 for cold start).
- Every HMC transition draws independent per-chain MH acceptance uniforms (`shape=log_a.shape`) rather than sharing a scalar uniform across chains.
- Cumulative `log_w` tracking (`log_w_new = log_w + (lp_new - logp)`) cancels intermediate densities identically across chained PSIS edits, and pre-lift resampling removes stale weights before adding new dimensions.
- `harness.py` passes only `dim`, `prev_dim`, and `counted_target` to `run_session`, stripping `name` and `edit_type` to prevent leakage.

## Guarantees

| | |
| :--- | :--- |
| In theory | Cumulative importance weighting from $q_{\text{base}}$ to $p_t$ is consistent whenever $p_t \ll q_{\text{base}}$ with finite weight variance. Systematic resampling followed by an exact MH-corrected HMC kernel leaves $p_t$ invariant. |
| Where it can break | Short HMC bridges (4 to 14 transitions) can retain finite-horizon warm-start bias if an edit moves the posterior far outside the cached support or introduces a disconnected mode. |
| What the harness checks | `CountedTarget` meters every element of every `vmap` call accurately (cap 50,000 calls per edit). Every edit must pass SWD $\le 1.0$ and mean error $/ \sqrt d \le 0.6$ against 2,000 cached reference draws, with normalized finite weights, no NaNs, at least 100 draws, and total wall time $\le 25$ s. |
| Measured | Held-in: 10,368 metered evaluations (vs 19,206 baseline), worst-edit SWD 0.309, score -7.195. Held-out: 8,748 metered evaluations (vs 12,804 baseline), worst-edit SWD 0.413, score -6.058. Total wall time 5.79 s (vs 11.35 s baseline). |

## Good to know

- Old `results.tsv` rows from `iter1` through `iter6` are marked `discard` because they relied on 240x `vmap` undercounting and contained the chained-PSIS and shared-uniform bugs.
- Reference draws are loaded from `.cache/104_incremental_diff/ref_sessions.npz` via `load_or_build_ref_sessions()` in `sessions.py`, which writes atomically via a temp file and rebuilds unreadable archives.
- The solver requires gradients of $\log p$ and uses no model metadata or edit-type labels.

## Files

- `incremental_diff.py`: incremental session solver (`run_session`).
- `sessions.py`: held-in (6 edits) and held-out (4 edits) regression sessions and reference cache builder.
- `harness.py`: per-edit gates, accurate `CountedTarget` metering, and session cost score.
- `program.md`: research brief.
- `results.tsv`: recorded runs (superseded undercounted runs marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
