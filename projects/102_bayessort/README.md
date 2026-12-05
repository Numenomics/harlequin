# 102 · BayesSort escalation cascade

A router that sends each posterior in a mixed portfolio through cheap inference first and escalates to tempered SMC or HMC only when its diagnostics fail.

| | |
| :--- | :--- |
| Output | Weighted particles, with a $\log Z$ estimate on the IS and SMC paths (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -82.3 held-in / -33.2 held-out, baseline -165 / -95.8 |
| Score | Minus the portfolio cost $\sum_m (\text{wall seconds} + 0.5 \times \text{target calls}/1000)$, higher is better |

## The idea

Timsort runs fast because real inputs often contain sorted runs that a cheap pass can exploit, falling back to merging only where needed. BayesSort applies the same pattern to posterior inference: many applied models are unimodal and near-Gaussian, so a mode search plus importance sampling suffices, while stiff, skewed, or multimodal models escalate to heavier samplers.

`solve_bayessort` in `timsort_router.py` orchestrates six fixed primitives from `primitives.py` with strict `plan_key` and `exec_key` separation. All planning, scouting, diagnostic IS probes, and soundness audits consume keys split from `plan_key`. Stage 1 runs a 24-start Adam mode scout (`prim_scout_lbfgs`). If it finds one basin, a 300-draw diagonal Laplace IS probe (`prim_pathfinder_is`) is audited on Pareto $\hat{k} < 0.7$, IS ESS at least 3%, IMQ kernel Stein discrepancy (`prim_stein_audit`) at most 3, and two independent soundness checks (`_tail_envelope_audit` and `_dispersed_basin_audit`). On a clean Stage 1 exit, the router consumes the terminal `ExecToken` and draws 400 fresh IS samples from the frozen proposal with `exec_key`. Stage 2 triggers when $\hat{k} \ge 0.7$: a 300-draw Student-t mixture probe (`prim_tail_repair`) audited the same way, followed on exit by a fresh 500-draw terminal batch with `exec_key`. Stage 3 consumes `exec_key` for tempered SMC (`prim_global_smc`) when multiple basins or an audit flag appear, or 4 chains of diagonally preconditioned HMC (`prim_geom_hmc`) otherwise.

## Tricks

- Strict `plan_key` vs `exec_key` separation prevents selection bias on early exits: planning probes decide which stage runs, and the returned samples always come from a fresh independent draw with `exec_key` after locking the terminal `ExecToken`.
- Two independent soundness audits guard every early exit. `_tail_envelope_audit` probes 10 random directions at 6 weighted standard deviations and flags the target if $\log p$ exceeds the Gaussian prediction by more than 6 nats. `_dispersed_basin_audit` runs 8 short Adam ascents from shells at 1 to 14 local standard deviations and flags competing near-stationary basins.
- The scout merges two endpoints into one basin when they are close or when $\log p$ at their midpoint is within 4 nats of the lower endpoint, avoiding false splits along a ridge.
- The HMC budget scales with the spread of the scout's diagonal curvature proxy: 40 warmup + 56 sampling iterations below a spread of 10, 100 + 120 up to 200, and 200 + 240 above.
- `prim_global_smc` starts from a mixture of a broad Gaussian (20%) and Gaussians at the scout modes (80%), choosing each temperature by bisection to hold ESS at 60% with one HMC rejuvenation step per temperature.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each terminal estimator is consistent on its own: fixed-proposal self-normalized IS drawn with `exec_key`, tempered SMC with MH rejuvenation, or HMC with frozen tuning after warmup. |
| Where it can break | A missed mode that neither the 24-start scout nor the 8-start dispersed audit reaches can still pass Stage 1 with no alarm. The curvature proxy in `primitives.py` perturbs all coordinates together and computes row sums of the Hessian rather than its exact diagonal on correlated targets. |
| What the harness checks | Per model, after resampling by the weights: SWD $\le 1.5$ against 2,000 reference draws and, on the two mixture models, mode-weight TVD $\le 0.15$. No NaNs. Both `stage1` and terminal `exec` `ExecToken`s consumed once. Total wall time $\le 60$ s. |
| Measured | Worst-model SWD 1.147 held-in and 1.253 held-out, worst TVD 0.082 and 0.115, 113,896 and 44,873 metered target calls, 40.33 s wall time. |

## Good to know

- The SWD gate is in raw units, so 1.5 is tight on `ill_cond_gaussian_100d` (measured 1.147) and loose on smaller-scale targets.
- `harness.py` puts no `max_evals` cap on `MeteredTarget` and does not score $\log Z$. The HMC path returns $\log Z$ as NaN.
- The portfolio has 10 held-in and 6 held-out models: synthetic Gaussians, Bayesian ridge regressions, a sinh-arcsinh skew, `rosenbrock_10d`, `eight_schools`, `hier_logistic`, `student_t_10d`, and two Gaussian mixtures. The router sees only `dim`, `log_prob`, and gradients.

## Files

- `timsort_router.py`: the routing policy, thresholds, `plan_key`/`exec_key` split, and Gen-2 audits. This is the file the research loop edits.
- `primitives.py`: the six fixed primitives (`prim_scout_lbfgs`, `prim_pathfinder_is`, `prim_stein_audit`, `prim_tail_repair`, `prim_geom_hmc`, `prim_global_smc`). Fixed.
- `harness.py`: the portfolio, per-model gates, `ExecToken` checks, and cost score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
