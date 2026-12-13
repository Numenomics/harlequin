# 105 · Spatial tracing-JIT samplers

An HMC sampler with a giant-step speculative fast path, early-exit geometric guards, reversible deoptimization bailout to a tiny-step safe integrator, and strict forward-backward guard verification for exact Tier-2 detailed balance.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.52 held-in / -4.00 held-out, baseline -2.95 / -4.29 |
| Score | Mean over targets of min-ESS per 1000 metered gradient evaluations minus $0.5\times$ the mean SWD to reference draws, higher is better |

## The idea

A tracing JIT compiler runs a fast speculative path, monitors lightweight runtime guards, and bails out to a safe interpreter when a guard fails. On spatially heterogeneous posteriors such as Neal's funnel, Rosenbrock valleys, and horseshoe regressions, a single global step size forces the whole trajectory to crawl at the speed of the stiffest neck.

`run_chains` in `spatial_jit.py` splits independent PRNG keys for initialization, warmup, and sampling (`k_init, k_warm, k_samp`), initializes half the chains from a displaced basin (+1.0 shift), and runs Nesterov dual averaging for `n_warmup` steps to compile a base step size `eps_base` targeting 80% acceptance. During sampling, each iteration attempts a speculative giant-step fast path (`eps_fast = 1.30 * eps_base`, `L_FAST = 12`, with mild $\pm 0.2$ log-uniform jitter) inside an early-exit `jax.lax.while_loop` (`_fast_path_guarded`). A geometric guard trips immediately if any step has per-step energy jump $\lvert \Delta H \rvert > 2.5$, max gradient magnitude $> 500$, or non-finite values. If the guard does not trip, the fast-path endpoint is accepted by standard MH (symmetric by leapfrog reversibility). If the guard trips, `lax.cond` bails out from $(q, p)$ to a tiny-step safe integrator (`eps_safe = eps_fast / 3`, `L_safe = 36`), then runs an early-exit reverse fast-path probe from $(q_{\text{safe}}, -p_{\text{safe}})$. If the reverse probe does not also trip the guard, the proposal is rejected (`accept = False`) to preserve exact detailed balance.

## Tricks

- `_fast_path_guarded` uses `jax.lax.while_loop` to abort on the first step that trips a geometric guard, saving gradient evaluations on both forward bailouts and reverse verification probes.
- Chains execute a single JIT-compiled `one_chain` scan sequentially across `n_chains = 4` instead of wrapping `lax.cond` inside `jax.vmap`. In JAX, `vmap` lowers `lax.cond` to execute both branches; avoiding `vmap` over `lax.cond` makes the safe bailout and reverse probe consume zero evaluations whenever the fast path succeeds.
- Partitioning phase space into fast-valid and guard-tripped states with mutual rejection across the boundary makes both the fast map and the safe bailout exact measure-preserving involutions on their respective domains, yielding exact Tier-2 detailed balance.
- `run_chains` records `last_deopt_rate` and `last_rev_reject_rate` for diagnostics (measured deoptimization rates range from 7% on `eight_schools` to 31% on `horseshoe_regression`, with 2% to 4% forward-backward symmetry rejections).

## Guarantees

| | |
| :--- | :--- |
| In theory | Both the fast-path and safe-path leapfrog integrators are symplectic and time-reversible. Enforcing mutual guard agreement between $(q, p)$ and $(q', -p')$ preserves exact detailed balance (`T2`) with respect to the target posterior. |
| Where it can break | On very tight funnel necks (`neals_funnel_20d`) with an isotropic mass matrix and `DEOPT_K = 3`, even the safe step size can struggle to reach the deepest throat within 400 draws, leaving high autocorrelation. |
| What the harness checks | `MeteredTarget` meters every gradient evaluation accurately (cap 150,000 calls per target). Zero NaNs, draws bounded below $10^6$, SWD $\le 25$ on funnels and $\le 5$ elsewhere, mean error $/ \sqrt d \le 3.5$, `gate_t2_exact_start_invariance` between standard and displaced chains on `rosenbrock_10d`, `eight_schools`, and `horseshoe_regression` (SWD $\le 3.0$, mean diff $\le 3.0$), wall time $\le 25$ s. |
| Measured | Held-in: mean min-ESS 2.449 per 1000 gradients (12.0x the honest baseline of 0.205), mean SWD 5.945 (score -0.524). Held-out: mean min-ESS 0.177 per 1000 gradients (1.3x baseline 0.136), mean SWD 8.359 (score -4.002). Wall time 15.15 s. |

## Good to know

- Old `results.tsv` rows (`baseline` and `iter1` through `iter7`) are marked `discard` because they relied on 4x `vmap` undercounting, reused warmup PRNG keys during sampling, and lacked the reversible deoptimization bailout.
- `harness.py` now uses `MeteredTarget` and runs `gate_t2_exact_start_invariance` across three targets (`rosenbrock_10d`, `eight_schools`, `horseshoe_regression`).
- The sampler requires gradients of $\log p$ and gives no estimate of $\log Z$.

## Files

- `spatial_jit.py`: Spatial Tracing-JIT sampler with reversible deoptimization (`run_chains`).
- `harness.py`: spatially heterogeneous targets, `MeteredTarget` metering, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (superseded undercounted runs marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
