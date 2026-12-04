# 106 · Progressive posterior streaming

An anytime importance sampler that emits a weighted posterior snapshot at 250, 1,000, 3,000 and 8,000 target evaluations, and keeps every earlier evaluation in each later snapshot.

| | |
| :--- | :--- |
| Output | Weighted particles at each checkpoint (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.569 held-in / -1.96 held-out, baseline -1.25 / -2.06 |
| Score | Minus the normalized area under the SWD curve over $\log_{10}$ evaluations at the four checkpoints, higher is better |

## The idea

A progressive JPEG shows a coarse image at once and sharpens it as more bytes arrive, without throwing away what it already showed. The sampler analogue is a usable posterior after a few hundred evaluations that improves at each checkpoint and reuses all earlier evaluations.

`run_progressive_stream` in `progressive_stream.py` starts with mode finding: 25 Adam steps from the origin, 4 restarts from scrambled Sobol points in $[-6, 6]^d$ with 12 steps each, clustering, and a Hutchinson estimate of the diagonal curvature at the main mode. These give a mixture of Student-t proposals with $\nu = 4$. At each checkpoint the code spends the remaining budget on new draws from the current proposal. It then reweights all particles drawn so far against the balance-heuristic mixture $q_{\mathrm{mix}} = \sum_k (n_k/N)\, q_k$ of every proposal used, which is deterministic-mixture multiple importance sampling (MIS). The next proposal comes from weighted EM on the whole cloud.

## Tricks

- The component choice and the Gaussian parts of each draw come from one scrambled Sobol sequence, cut into blocks that start at powers of two. Such blocks keep their low-discrepancy balance. The Student-t scale variable uses i.i.d. uniforms, since extreme Sobol quantiles gave pathological scales.
- The EM step is damped against degenerate early snapshots. The weights get a 15% uniform floor, particles are winsorized at 3 weighted standard deviations, component covariances shrink 20% toward the global one, and means move 40% of the way per iteration.
- Restart modes join the proposal only if they lie more than 2.5 from the main mode and are within 2 nats of its log density, which drops starts that did not converge.
- The code records each batch of target evaluations with `_record_eval` before it evaluates the batch, so the meter counts every draw.

## Guarantees

| | |
| :--- | :--- |
| In theory | For fixed proposals, self-normalized deterministic-mixture MIS is consistent as the number of draws grows, provided the mixture covers the posterior. |
| Where it can break | Each proposal is fitted to the earlier draws, and those draws are then reweighted against it. This is adaptive multiple importance sampling (AMIS), whose consistency needs extra conditions that the code does not check. A mode that the 5 starting points miss gets no proposal component, and the weights cannot recover it. |
| What the harness checks | Evaluations used never exceed a checkpoint and never decrease. Normalized finite weights and finite positive ESS at every checkpoint. Terminal SWD $\le 10$ and mean error per $\sqrt d$ $\le 10$. At most 8,000 target calls, total wall time $\le 20$ s. |
| Measured | Held-in: area 0.569, final SWD 0.358. Held-out: area 1.96, final SWD 1.92. Wall time 18.6 s in the best run and 11.3 s for the current code with identical scores. |

## Good to know

- The held-out targets (`student_t_10d`, `german_credit`) barely improved: area 1.96 against 2.06 for the baseline, with a final SWD near 1.9.
- Each snapshot reports Pareto $\hat k$ and ESS as error indicators. The harness checks only that the ESS is finite and positive. It does not test whether these indicators track the real error.
- The terminal gates are very loose. An SWD of 10 in raw units passes.
- The method needs gradients of $\log p$ for mode finding and the Hutchinson probes, and only $\log p$ for the draws.

## Files

- `progressive_stream.py`: the streaming sampler, `run_progressive_stream`. This is the file the research loop edits.
- `harness.py`: the checkpoints, the gates and the area score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
