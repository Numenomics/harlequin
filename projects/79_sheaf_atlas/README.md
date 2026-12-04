# 79 · Čech-nerve / sheaf-glued local atlas posteriors

A project to cover curved posteriors (rings, bananas) with local charts glued into one normalized density. The code so far is a baseline: a uniform mixture of 8 diagonal Laplace Gaussians.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.130 held-in / -0.135 held-out |
| Score | Mean IS-ESS fraction $- 0.2 \times$ mean SWD, higher is better |

## The idea

One Gaussian cannot follow a ring or a Rosenbrock banana. An atlas of local charts can, if the charts fit the local geometry and their overlaps are weighted so the glued density stays normalized. `program.md` proposes tangent-space charts with full or low-rank covariances aligned to the curvature, partition-of-unity chart weights, and local diffeomorphic warps with exact Jacobians. None of this is built.

`fit_and_sample_sheaf_atlas` in `sheaf_atlas.py` runs 8 short L-BFGS-B searches (18 iterations, box $[-4, 4]^d$) from $\mathcal N(0, I)$ starts. At each end point it builds a diagonal Gaussian from a forward finite-difference Hessian diagonal. It returns 512 draws from the uniform mixture of these 8 components and the exact mixture $\log q$.

## Tricks

- The mixture density is a log-sum-exp over components, so $\log q$ is exact and normalized.
- To save calls, the Hessian diagonal is probed only in the first 4 coordinates. The other coordinates get the mean of those 4 (at least 0.5). Curvatures are floored at 0.25 and scales are clipped to $[0.25, 2.5]$.
- Nothing further is built. The charts are axis-aligned and equally weighted, and nothing merges duplicates or spreads them along the ring.

## Guarantees

| | |
| :--- | :--- |
| In theory | With exact $\log q$ and $q > 0$ everywhere, self-normalized importance sampling with $q$ is consistent as the number of draws grows. |
| Where it can break | Axis-aligned Gaussians fit curved targets poorly, so the importance weights are heavy-tailed and a few draws carry most of the weight. |
| What the harness checks | No NaNs, wall time $\le 10$ s, at most 50,000 target calls. `gate_asymptotic_exact` with SWD $\le 6.0$ and scaled mean error $\le 6.0$, both computed on the raw draws from $q$. |
| Measured | IS-ESS fraction 0.028 held-in and 0.017 held-out. Mean $\hat k$ 1.29 and 1.12, above the usual 0.7 limit for reliable importance sampling. SWD 0.789 and 0.760. |

## Good to know

- SWD and mean error are computed on the unweighted draws from $q$. They measure the proposal, not the importance-weighted estimate.
- The gate thresholds of 6.0 are loose. $\hat k$ is logged but not gated.
- The harness does not check that `log_q` is the density of the draws.
- The Rosenbrock reference is exact: the target factorizes into pairs that can be sampled in closed form. The ring reference draws the radius from $\mathcal N(R, \sigma^2)$ with a uniform direction. That omits the $r^{d-1}$ factor of the target density, so the reference is not exact. It puts the radius slightly too small.
- The method needs gradients. It can place charts on several modes, but only where the 8 random starts happen to land.

## Files

- `sheaf_atlas.py`: the chart fit and mixture sampler. This is the file the research loop edits.
- `harness.py`: the ring and Rosenbrock targets, the reference draws, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
