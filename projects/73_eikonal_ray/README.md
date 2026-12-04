# 73 · Optical eikonal / Snell's-law ray-tracing samplers

Sampling targets whose log density has kinks, such as Laplace posteriors and sharp ridges. The project is named after ray tracing with exact refraction at interfaces, but the code so far is only the baseline: leapfrog Hamiltonian Monte Carlo (HMC) using subgradients.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 1.62 held-in / 0.86 held-out |
| Score | Minimum split-ESS per 1000 target calls minus 0.5 times SWD, averaged over targets. Higher is better |

## The idea

Where $\log p$ has a kink, the gradient jumps. Leapfrog then steps across the interface with the force from one side only. The energy error becomes first order in the step size, and acceptance falls. An interface-aware integrator finds where the trajectory crosses, stops there and continues with the force from the other side. Where the density itself jumps, the momentum refracts or reflects by Snell's law, as in reflection-refraction HMC. `program.md` lists exact Snell-law reflection at nonsmooth interfaces, event-driven piecewise-deterministic HMC, and reflexive PDMPs. None of them is built.

`sample_eikonal_ray` in `eikonal_ray.py` runs 4 chains of HMC with unit mass and 5 leapfrog steps, using the sign-based subgradient that the target returns. Each chain has 60 warmup and 350 kept iterations and starts from $N(0, 0.5^2 I)$.

## Tricks

- During warmup the step size moves multiplicatively toward a 0.65 acceptance rate, clipped to $[10^{-3}, 0.5]$.
- Nothing further is built. The integrator does not detect or treat the interfaces.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each leapfrog substep is a shear that depends on position or momentum only. The map is volume-preserving and reversible even when the gradient jumps, so the Metropolis step keeps the target invariant. The chain is exact in the limit of long run time. |
| Where it can break | The kinks cost efficiency. The step size has to shrink to keep acceptance up near the interfaces. Short runs of 350 draws then mix slowly along the wide axes. |
| What the harness checks | At most 50,000 calls per target. No NaNs. SWD $\le 5.0$ and mean error per $\sqrt d$ $\le 5.0$ against 1024 reference draws. Wall time $\le 10$ s. |
| Measured | ESS per 1000 target calls is 1.74 held-in and 1.08 held-out. SWD is 0.24 held-in and 0.44 held-out. Wall time 0.76 s. |

## Good to know

- It needs (sub)gradients. A run uses about 9,800 of the 50,000 allowed calls.
- The targets are `laplace_aniso_8d` (axis-aligned Laplace, scales 0.4 to 2.5) and `sharp_ridge_6d` (a $\lvert x_0 - x_1^2 \rvert / 0.25$ ridge with a Gaussian envelope) held-in, and `laplace_rotated_12d` held-out. In the rotated target the kinks lie on hyperplanes that are not aligned with the axes.
- The Laplace references are exact draws. The ridge reference is sampling-importance-resampling from 20,000 proposals, so it is itself approximate.
- The brief lists "exact involution / MH detailed balance" as a gate. The harness does not test it. It checks only the bounds above.
- It is a local sampler and gives no $\log Z$.

## Files

- `eikonal_ray.py`: the HMC baseline. This is the file the research loop edits.
- `harness.py`: the nonsmooth targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
