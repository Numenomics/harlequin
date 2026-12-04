# 19 · Optimal posterior distillation

A compressor that turns 20 000 posterior draws into 50 weighted super-particles, by k-means followed by sliced quantile matching.

| | |
| :--- | :--- |
| Output | 50 weighted particles, no $\log Z$ (`weighted_particles`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -0.556 held-in / -0.445 held-out, baseline -1.53 / -1.50 |
| Score | $-(\text{weighted SWD} + \text{tail error} + \text{mean-and-std error})$ against the input draws, higher is better |

## The idea

A small weighted coreset is cheap to store and to push through downstream computations. The question is where to put 50 points so that they reproduce the full draw set. Plain thinning (the baseline) wastes points in the bulk and misses the tails. Euclidean quantization (k-means) is optimal for squared distance, but on its own it scored worse than thinning on this metric: cluster means pull inward and the tails shrink.

`distill_posterior` in `distill.py` starts from a k-means coreset and then moves the particles to fit the metric the harness uses. For a set of random directions, each particle's weighted-CDF position along the direction gives a target value: the reference quantile at that position. The particle moves toward those targets by a least-squares step in the span of the directions. This is a Lloyd-type iteration in sliced Wasserstein geometry.

## Tricks

- Directions come in blocks of up to 32. Within a block the update is a ridge-regularized $K \times K$ solve per particle, batched over particles, with a trust region of twice the particle spread and damping 0.9. A forward sweep over 12 blocks is followed by a reverse sweep, so the early blocks are not simply overwritten by the late ones.
- k-means masses are very uneven. A few large clusters crowd the weighted CDF near 0 and 1 and ruin quantile resolution. The weights are tempered to $w^{0.65}$ and renormalized.
- A final axis pass sorts each coordinate and moves it to the reference marginal quantiles at the weighted-CDF positions. This pins the 5% and 95% marginal quantiles almost exactly (tail error 0.0085).
- Up to 4 seeds run within a 0.3 s budget. Each candidate is scored on 64 internal directions that differ from the harness's directions, and the best one is kept. Up to 3 polish rounds with fresh direction banks follow, accepted only if the internal score improves by 1%.

## Guarantees

| | |
| :--- | :--- |
| In theory | None beyond the input. The particles are synthetic points, not draws, and the weights are a tempered heuristic. More particles or more sweeps lower the error, but no limit result is shown. |
| Where it can break | The fit targets one-dimensional projections and marginals. Joint structure that random projections miss (thin curved ridges, small separated modes) can be lost. Particles can land between modes. |
| What the harness checks | Shapes `(50, D)` and `(50,)`, weights non-negative and summing to 1 within $10^{-6}$, no NaN, at most 1.0 s per chain. |
| Measured | Weighted SWD 0.477 held-in and 0.354 held-out. Tail error 0.0085 and 0.0089. Mean-and-std error 0.070 and 0.083. Slowest chain 0.90 s. |

## Good to know

- The reference for every metric is the input draw set itself. The score measures how well the 50 points compress those 20 000 draws, not how close they are to the true posterior. The input chains are subsamples of cached reference draws.
- The best run had a slowest chain of 0.90 s, close to the 1.0 s limit. The time budgets make the result depend on machine speed. Later runs with 8-block polish banks (the current constants) took about 0.5 to 0.6 s and scored -0.561 held-in.
- The code computes target means and standard deviations, but the moment calibration step is no longer called. The mean-and-std error is left to the quantile passes.
- It needs only the draws. The `log_prob` argument is ignored.
- Weighted SWD is not standardized. The tail and mean-and-std terms are in reference standard deviations.

## Files

- `distill.py`: the compressor. This is the file the research loop edits.
- `harness.py`: loads the cached chains, runs the compressor, checks shapes, weights and time, and computes the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
