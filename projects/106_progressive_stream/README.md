# 106 · Progressive posterior streaming

An anytime importance sampler that emits a weighted posterior snapshot at 250, 1,000, 3,000, and 8,000 target evaluations, folding every earlier evaluation into each later snapshot.

| | |
| :--- | :--- |
| Output | Weighted particles at each checkpoint (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.638 held-in / -1.94 held-out, baseline -1.25 / -2.06 |
| Score | Minus the normalized area under the SWD curve over $\log_{10}$ evaluations at the four checkpoints, higher is better |

## The idea

A progressive JPEG renders a coarse image right away and sharpens it as more data arrives without discarding earlier pixels. The sampler analogue emits a usable weighted posterior after a few hundred evaluations, improves it at each checkpoint, and reuses all earlier evaluations.

`run_progressive_stream` in `progressive_stream.py` starts with mode finding: 25 Adam steps from the origin, 4 restarts from scrambled Sobol points in $[-6, 6]^d$ with 12 steps each, clustering, and a 3-probe Hutchinson diagonal curvature estimate at the main mode. These form a Student-t mixture proposal (`_Mixture`) with $\nu = 4$ and exact normalizing constant $-\frac{1}{2}\log|\Sigma|$. At each checkpoint, the solver spends the remaining budget on new draws from the current proposal using `jax.vmap(counted_target.log_prob)`. It reweights all particles drawn so far against the deterministic-mixture balance heuristic $q_{\mathrm{mix}} = \sum_k (n_k/N)\, q_k$, and fits the next proposal by damped weighted EM (`_weighted_em`) on the full cloud.

## Tricks

- Component selection and Gaussian directions come from one scrambled Sobol sequence split into power-of-two aligned blocks, which preserves low-discrepancy balance across checkpoints. The Student-t chi-square scale variable uses i.i.d. uniforms clipped only to $[10^{-12}, 1 - 10^{-12}]$ so the sampling distribution matches `_Mixture.log_prob`.
- The EM update damps against noisy early snapshots: weights get a 15% uniform floor, particles are winsorized at 3 weighted standard deviations, component covariances shrink 20% toward the global covariance, and means move 40% per iteration.
- Exploratory restart modes join the initial mixture only if they lie more than 2.5 from the main mode and stay within 2 nats of its log density.
- All target calls go through the public `MeteredTarget` methods (`log_prob`, `value_and_grad`, `total_calls`) with `custom_vmap` batch accounting.

## Guarantees

| | |
| :--- | :--- |
| In theory | For fixed proposals, self-normalized deterministic-mixture MIS is consistent as the sample count grows when the mixture covers the posterior. |
| Where it can break | Proposals adapt to earlier draws and those same draws are reweighted against them (adaptive MIS), which needs extra regularity conditions not checked by the code. A mode missed by the 5 mode-finding starts gets no proposal component. |
| What the harness checks | `MeteredTarget` total calls at most 8,000. Reported checkpoint evaluations non-decreasing and within each budget. Normalized finite weights and positive finite ESS at every checkpoint. Terminal SWD $\le 10$ and mean error per $\sqrt{d}$ $\le 10$. Total wall time $\le 20$ s. |
| Measured | Held-in: area 0.638, final SWD 0.322. Held-out: area 1.94, final SWD 1.90. Wall time 8.21 s. |

## Good to know

- The held-out score is dominated by `student_t_10d`, where heavy tails give a 1,000-sample SWD near 3.5 even when the stream reaches Pareto $\hat{k} = 0.12$ and ESS above 4,500. On `german_credit`, SWD drops from 0.41 to 0.24 across the four checkpoints.
- Each snapshot reports Pareto $\hat{k}$ and ESS as live error certificates, though `harness.py` only checks that ESS is finite and positive.
- The terminal gates are loose (SWD $\le 10$ in raw units).
- Mode finding and Hutchinson curvature probes require gradients of $\log p$; particle evaluations use only $\log p$.

## Files

- `progressive_stream.py`: the streaming sampler (`run_progressive_stream`, `_Mixture`, `_weighted_em`). This is the file the research loop edits.
- `harness.py`: checkpoints, `MeteredTarget` metering, gates, and AUC-ET scoring. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
