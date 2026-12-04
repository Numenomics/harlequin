# 102 · BayesSort escalation cascade

A router that sends each posterior in a mixed portfolio through cheap inference first and escalates to tempered SMC or HMC only when its diagnostics fail.

| | |
| :--- | :--- |
| Output | Weighted particles, with a $\log Z$ estimate on the IS and SMC paths (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -68.0 held-in / -26.0 held-out, baseline -165 / -95.8 |
| Score | Minus the portfolio cost $\sum_m (\text{wall seconds} + 0.5 \times \text{target calls}/1000)$, higher is better |

## The idea

Timsort is fast because real inputs often contain sorted runs that a cheap pass can exploit, and it falls back to merging only where they are absent. BayesSort applies the same pattern to inference: most applied posteriors are unimodal and close to Gaussian, so a mode search plus importance sampling is often enough. The expensive samplers should run only on the stiff, skewed or multimodal models.

`solve_bayessort` in `timsort_router.py` orchestrates six fixed primitives from `primitives.py`. Stage 1 runs a 24-start Adam mode scout. If it finds one basin, a diagonal Laplace proposal at the mode gives 400 IS draws. The router exits with them if Pareto $\hat k < 0.7$, the IS ESS is at least 3% of the draws, and an IMQ kernel Stein discrepancy (KSD) on 40 resampled draws is at most 3. Stage 2 applies when $\hat k \ge 0.7$: a defensive mixture of two Student-t proposals with 500 draws, audited the same way. Stage 3 runs tempered SMC with mode-seeded initial particles when the scout found several basins and its best point has a gradient norm below 1.2, or when an audit flagged the target. Otherwise it runs 4 chains of diagonally preconditioned HMC from the scout's mode.

## Tricks

- Two independent soundness audits guard every early exit. A tail-envelope audit probes 10 random directions at 6 weighted standard deviations and flags the target if $\log p$ exceeds the Gaussian prediction by more than 6 nats. A dispersed-basin audit runs 8 short ascents from shells at 1 to 14 local standard deviations and flags a competing near-stationary basin. Both were added after the fuzzer in project 108 found false-confidence failures.
- The scout merges two endpoints into one basin when they are close or when $\log p$ at their midpoint is within 4 nats of the lower endpoint. That avoids counting points on one ridge as separate modes.
- The HMC budget scales with the spread of the scout's diagonal curvature proxy: 40 + 56 iterations below a spread of 10, 100 + 120 up to 200, 200 + 240 above.
- The SMC primitive starts from a mixture of a broad Gaussian (20%) and Gaussians at the scout modes (80%). It picks each temperature by bisection to keep the ESS at 60%, so the router uses one HMC rejuvenation step per temperature.
- Each stage consumes a single-use `ExecToken`. The harness fails the run if Stage 1 never consumed its token or if any token is used twice.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each terminal estimator is consistent on its own: self-normalized IS with a fixed proposal, tempered SMC with MH rejuvenation, or HMC with frozen tuning after warmup. |
| Where it can break | The early-exit decision uses the same IS draws that are then returned, so the exit is a selection on the estimate. A missed mode that no scout or audit start reaches gives a confident Stage 1 answer from one basin with no alarm. The curvature proxy shifts all coordinates at once and returns row sums of the Hessian, so on correlated targets it is not the diagonal. |
| What the harness checks | Per model, after resampling by the weights: SWD $\le 1.5$ against 2,000 reference draws and, on the two mixture models, mode-weight TVD $\le 0.15$. No NaNs. Stage 1 token consumed. Total wall time $\le 60$ s. |
| Measured | Best run (iter6): worst-model SWD 1.41 held-in and 1.26 held-out, worst TVD 0.048 and 0.077, 98,723 and 35,772 target calls, 30.2 s. |

## Good to know

- The code today is the later "gen2 hardening" version with the two audits. Its last logged score is -81.8 held-in / -29.2 held-out at 47.2 s, with the same SWD and TVD figures. The status line reports the iter6 run, which had no audits.
- The SWD is in raw units, and the worst held-in model sits at 1.41 against a limit of 1.5. On small-scale targets such as `ill_cond_gaussian_100d` the same limit is loose.
- The harness puts no cap on target calls and does not check $\log Z$. The HMC path returns $\log Z$ as NaN.
- `ExecToken` checks that each stage token is used at most once. It does not stop Stage 3 from using scout results, and the router relies on that for its initial points.
- The portfolio has 10 held-in and 6 held-out models: synthetic Gaussians, Bayesian ridge regressions, a sinh-arcsinh skew, `rosenbrock_10d`, `eight_schools`, `hier_logistic`, `student_t_10d` and two Gaussian mixtures. The router sees only `dim`, `log_prob` and gradients.

## Files

- `timsort_router.py`: the routing policy, thresholds and audits. This is the file the research loop edits.
- `primitives.py`: the six fixed primitives (mode scout, Laplace IS, KSD audit, Student-t tail repair, preconditioned HMC, tempered SMC). Fixed.
- `harness.py`: the portfolio, the per-model gates and the cost score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
