# 19 · Optimal posterior distillation

A compressor that turns 20,000 posterior draws into 50 weighted super-particles using k-means initialization followed by sliced quantile matching.

| | |
| :--- | :--- |
| Output | 50 weighted particles, no $\log Z$ (`weighted_particles`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -0.587 held-in / -0.502 held-out, baseline -1.528 / -1.503 |
| Score | $-(\text{weighted SWD} + \text{tail error} + \text{mean-and-std error})$ against the input draws, higher is better |

## The idea

A small weighted coreset is cheap to store and pass through downstream computations. The task is placing 50 weighted points to reproduce the full draw set. Uniform thinning (the baseline) wastes points in the bulk and misses the tails. Plain k-means minimizes squared Euclidean distance, which pulls cluster centers inward and shrinks tails, scoring worse than thinning on this metric.

`distill_posterior` in `distill.py` starts from a k-means coreset on a 4,000-draw subsample and moves particles to fit the sliced Wasserstein geometry. Along blocks of Haar-random orthonormal directions from `_sample_dir_blocks`, `_sliced_refine` maps each particle's weighted-CDF position to the matching reference quantile and solves the ridge-regularized Gram system `(gram + reg * I) v = resid` for the minimum-norm step `v @ blk_dirs.T` in the direction span.

## Tricks

- Directions are drawn in blocks of up to 32 as Haar-random orthonormal frames via batched QR in `float32`. Because each block is orthonormal, the Gram solve is well-conditioned and exact. Each update uses damping 0.9 and a trust region of twice the particle spread. A forward sweep over 10 blocks is followed by a reverse sweep so later blocks do not overwrite earlier ones.
- k-means cluster masses are uneven, which crowds weighted-CDF positions near 0 and 1. Weights are tempered to $w^{0.65}$ and renormalized before the final marginal pass.
- `_axis_quantile_pass` sorts each coordinate and moves it to the reference marginal quantiles at the weighted-CDF positions, pinning the 5% and 95% marginal quantiles (tail error 0.0066 held-in and 0.0069 held-out).
- Up to 4 seeds run within a 0.20 s budget measured from entry. Each candidate is scored on 64 held-out internal directions distinct from the harness directions. Up to 3 polish rounds of 6 blocks follow within a 0.32 s budget, accepted only when the internal score improves by at least 1%.

## Guarantees

| | |
| :--- | :--- |
| In theory | None beyond the input draws. The particles are synthetic points rather than draws, and weight tempering is a heuristic. Increasing particle count or direction sweeps lowers approximation error, with no formal limit proof here. |
| Where it can break | The updates match one-dimensional projections and marginals. Joint structure missed by random projections (thin curved ridges or small separated modes) can be lost, and particles can land between modes. |
| What the harness checks | Shapes `(50, D)` and `(50,)`, weights non-negative and summing to 1 within $10^{-6}$, no NaN, at most 1.0 s per chain. |
| Measured | Weighted SWD 0.481 held-in and 0.389 held-out. Tail error 0.0066 and 0.0069. Mean-and-std error 0.100 and 0.106. Slowest chain 0.891 s. |

## Good to know

- The reference for every metric is the input draw set itself. The score measures how well 50 points compress those 20,000 draws rather than distance to the true posterior.
- The internal time budgets (0.20 s candidate search, 0.32 s polish) make the exact number of seeds and polish rounds depend on machine load.
- The compressor uses only the draws and ignores the `log_prob` argument.
- Weighted SWD is in raw coordinate units, while the tail and mean-and-std terms are normalized by reference standard deviations.

## Files

- `distill.py`: the compressor (`distill_posterior`). This is the file the research loop edits.
- `harness.py`: loads cached chains, runs the compressor, checks shapes, weights and runtime, and computes the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
