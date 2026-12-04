# 16 · Branchless GPU nested sampling kernels

The constrained MCMC step inside a nested sampler: a jitted, fixed-step kernel that moves all 128 live points at once inside the likelihood contour $L(\theta) > L^*$.

| | |
| :--- | :--- |
| Output | Weighted dead points with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.214 held-in / -0.244 held-out, baseline -0.477 / -0.204 |
| Score | $-(\lvert \widehat{\log Z} - \log Z \rvert + \text{SWD})$, averaged over problems, higher is better |

## The idea

Nested sampling needs, at each iteration, new points from the prior restricted to $L(\theta) > L^*$. The usual answer is a short MCMC run from a copy of a surviving live point. On a GPU, per-particle loops with variable lengths (slice sampling with shrinkage, rejection until success) waste the batch. `evolve_particles` in `constrained_kernel.py` runs a fixed number of steps under `lax.scan`, with every particle doing the same work. A rejected proposal keeps the old point.

The harness owns the outer nested sampling loop: 128 live points, 8 deleted per iteration, 140 iterations, 12 kernel steps per iteration. The kernel only has to mix fast inside the contour.

## Tricks

- The ensemble is split in two halves. The even half moves with the odd half held fixed as partners, then the odd half moves using the updated even half. This is the conditional form of the affine-invariant stretch move, which keeps detailed balance. A fully simultaneous stretch move biased the ensemble inward.
- Each proposal is a stretch move with probability 0.5 and a random walk with probability 0.5. The stretch move $y = x_j + z(x - x_j)$, with $g(z) \propto z^{-1/2}$ on $[1/2, 2]$, adapts to anisotropy and bananas through the partner $x_j$. Its acceptance includes the $z^{d-1}$ factor.
- The random walk is preconditioned with the Cholesky factor of the live-point covariance, with scale $2.38 / \sqrt{d}$. The covariance is computed once at the start of each kernel call and stays fixed during the call, so each call is a valid Metropolis kernel.
- The hard constraint enters the accept mask as a Boolean: accept only if $L(y) > L^*$, the log values are finite, and the Metropolis test on the prior passes. There is no branch.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each kernel step leaves the constrained prior invariant. Nested sampling with exact constrained draws gives a consistent $\log Z$ and posterior weights as the number of live points grows. |
| Where it can break | 12 steps may not decorrelate a new point from the copy it started from. Correlated replacements bias the shrinkage estimate and so $\log Z$. With separated modes, the stretch move can propose across modes, but a mode that loses all live points is lost for good. |
| What the harness checks | Every returned particle satisfies $L > L^*$ (checked again with the true likelihood). No NaN or Inf. Mean $\lvert \widehat{\log Z} - \log Z \rvert \le 1.5$ per split. Total wall time $\le 25$ s. |
| Measured | $\log Z$ error 0.137 held-in and 0.160 held-out. SWD 0.077 held-in and 0.084 held-out against exact posterior draws. Wall time 14.8 s. |

## Good to know

- The held-out score is worse than the baseline (-0.244 against -0.204). Only the held-in score improved.
- One seed per problem, so the scores are noisy. A tested variant with two stretch generations per step scored -0.141 held-in and -0.313 held-out and was not kept.
- The kernel ignores the `step_scale` argument that the harness passes.
- The harness does not check that the kernel is branchless. The `lax.scan` structure is what makes it so.
- It needs only log prior and log likelihood evaluations, no gradients. Test problems are small (4 to 8 dimensions) and have exact $\log Z$ and exact posterior draws.

## Files

- `constrained_kernel.py`: the constrained kernel. This is the file the research loop edits.
- `harness.py`: the test problems, the nested sampling loop, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
