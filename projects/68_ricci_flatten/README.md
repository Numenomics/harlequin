# 68 · Discrete Ricci-flow posterior flattening

Sampling funnels and curved ridges in coordinates where the posterior is flat. The project is named after Ricci-flow flattening, but the code so far is only the baseline: diagonal-preconditioned Hamiltonian Monte Carlo (HMC) in the original coordinates.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -4.0 held-in / -7.8 held-out |
| Score | Minimum split-ESS per 1000 target calls minus 0.5 times SWD, averaged over targets. Higher is better |

## The idea

Neal's funnel and the Rosenbrock banana have curvature that changes by orders of magnitude across the support. One step size cannot fit the neck and the mouth of a funnel at once. The planned fix is a diffeomorphism $\theta = \phi(z)$ that makes the pulled-back density $p(\phi(z)) \lvert \det J_\phi(z) \rvert$ close to flat, so that HMC in $z$ sees uniform curvature. `program.md` lists Ricci-curvature flattening maps, non-centred or radial-exponential funnel warps, and learned triangular or spline transport. None of them is built.

`sample_ricci_flatten` in `ricci_flatten.py` runs 4 chains of HMC with 5 leapfrog steps. Each chain has 80 warmup and 250 kept iterations and starts from $N(0, 0.8^2 I)$.

## Tricks

- During warmup the step size moves multiplicatively toward a 0.65 acceptance rate, clipped to $[10^{-3}, 0.5]$. At the last warmup step the inverse mass matrix becomes the per-coordinate variance of the last 40 warmup positions, clipped to $[0.01, 25]$.
- Nothing further is built. The step size is not re-tuned after the mass matrix changes.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a fixed step size and mass matrix and a Metropolis correction leaves the target invariant. It is exact in the limit of long run time. |
| Where it can break | In the funnel, a step size that is stable in the mouth is unstable in the neck. The Metropolis step rejects those trajectories, so chains rarely enter the neck and stick when they do. With 250 draws per chain this bias does not wash out. The code reports no divergences. |
| What the harness checks | At most 50,000 calls per target. No NaNs. Every value $\lvert x \rvert \le 10^6$. SWD $\le 25$ and mean error per $\sqrt d$ $\le 25$ against cached reference draws. Wall time $\le 10$ s. |
| Measured | ESS per 1000 target calls is 0.69 held-in and 0.92 held-out. SWD is 9.4 held-in and 17.5 held-out. Wall time 3.3 s. |

## Good to know

- It needs gradients. Each iteration costs 6 gradient calls, because the leapfrog recomputes the gradient at the start point. One run uses about 7,900 of the 50,000 allowed calls.
- SWD is in raw units. The funnel's $x$ coordinates scale with $e^{v/2}$, so raw SWD is large even for a decent sampler, and the gate of 25 is loose. The SWD term dominates the score.
- The brief lists "exact change-of-variables Jacobian + MH detailed balance" as a gate. The harness does not test either. It checks only the bounds above.
- The targets are `neals_funnel_10d` and `rosenbrock_10d` held-in, and `neals_funnel_20d` held-out.
- It is a local sampler and gives no $\log Z$.

## Files

- `ricci_flatten.py`: the HMC baseline. This is the file the research loop edits.
- `harness.py`: the target list, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
