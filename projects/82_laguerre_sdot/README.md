# 82 · Semi-discrete OT Laguerre power-diagram cell samplers

A project to build an importance-sampling proposal from semi-discrete optimal transport: a power diagram whose cells each carry the right share of target mass. The code so far is a baseline: an equal-weight Gaussian mixture on k-means centers. No power diagram and no transport problem is built.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.021 held-in / -0.086 held-out |
| Score | Mean IS-ESS fraction $- 0.2 \times$ mean SWD, higher is better |

## The idea

In semi-discrete optimal transport the target is split into Laguerre (power) cells around a set of sites. Each cell's dual weight is tuned so that the cell holds a given share of the target mass. A proposal that samples within cells in proportion to those shares would put mass where the target has it, even for rings and separated modes. `program.md` proposes this, plus anisotropic cell covariances and piecewise-affine transport maps. None of it is built.

`fit_and_sample_laguerre_sdot` in `laguerre_sdot.py` draws 64 points from $\mathcal N(0, 1.5^2 I)$ and runs 12 unadjusted Langevin steps with step $h = 0.25/\sqrt d$. It clusters the points with 10 rounds of k-means into 8 centers. Each center gets a diagonal Gaussian with the per-coordinate spread of its cluster, clipped to $[0.35, 2.5]$. It returns 512 draws from the equal-weight mixture and the exact mixture $\log q$.

## Tricks

- The mixture density is a log-sum-exp over components, so $\log q$ is exact and normalized.
- The Voronoi cells of the k-means step only assign points to centers. The proposal components are full Gaussians and are not restricted to their cells.
- Nothing further is built. The weights are equal, and the 12 Langevin steps with $h \le 0.125$ move the points little from their starting cloud.

## Guarantees

| | |
| :--- | :--- |
| In theory | With exact $\log q$ and $q > 0$ everywhere, self-normalized importance sampling with $q$ is consistent as the number of draws grows. |
| Where it can break | Equal weights and axis-aligned components fit neither unequal mode masses nor a ring shell well. The weights become heavy-tailed and a few draws dominate. |
| What the harness checks | No NaNs, wall time $\le 10$ s, at most 50,000 target calls. `gate_asymptotic_exact` with SWD $\le 6.0$ and scaled mean error $\le 6.0$, both computed on the raw draws from $q$. |
| Measured | IS-ESS fraction 0.101 held-in and 0.037 held-out. Mean $\hat k$ 0.68 and 1.02. SWD 0.608 and 0.613. Wall time 0.47 s. |

## Good to know

- SWD and mean error are computed on the unweighted draws from $q$. They measure the proposal, not the importance-weighted estimate.
- The gate thresholds of 6.0 are loose. $\hat k$ is logged but not gated. Held-out $\hat k$ above 0.7 means the importance-sampling estimates there are unreliable.
- The harness does not check that `log_q` is the density of the draws.
- The ring reference draws the radius from $\mathcal N(R, \sigma^2)$ with a uniform direction and omits the $r^{d-1}$ factor of the target density. It is not exact, and the gap grows with dimension. The Gaussian-mixture references are exact.
- The method needs gradients (for the Langevin warm-up). It does not estimate $\log Z$.

## Files

- `laguerre_sdot.py`: the mixture fit and sampler. This is the file the research loop edits.
- `harness.py`: the mixture and ring targets, the reference draws, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
