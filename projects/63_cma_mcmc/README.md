# 63 · CMA-ES covariance-adapted MCMC

A gradient-free random-walk Metropolis sampler whose proposal covariance and step size are learned during burn-in with the CMA-ES update rules, then frozen for sampling.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 7.16 held-in / 4.97 held-out, baseline 4.85 / 3.72 |
| Score | Minimum split-ESS per 1000 draws minus 0.5 times the sliced Wasserstein distance (SWD), averaged over targets. Higher is better |

## The idea

Random-walk Metropolis on an ill-conditioned target needs a proposal covariance close to the posterior covariance. Without gradients, the sampler has to learn that shape from log-density values alone. The covariance matrix adaptation evolution strategy (CMA-ES) does exactly that for optimization: it ranks a population by fitness and updates a covariance from the best members and from evolution paths.

`sample_cma_mcmc` in `cma_mcmc.py` runs 32 walkers (40 in 20 D), each a separate random-walk Metropolis chain with proposal $x + 2.38\, d^{-1/2} \sigma\, C^{1/2} z$. For 600 burn-in steps, it treats the current walker positions as a CMA-ES population and updates $C$ and $\sigma$ after every step. For the next 400 steps $C$ and $\sigma$ stay fixed, and those steps are the output. The baseline was the `emcee` affine-invariant stretch move.

## Tricks

- The update uses the standard CMA-ES rules (Hansen's default weights and learning rates). Rank-$\mu$ learns $C$ from the better half of the walkers ranked by $\log p$. Rank-1 uses the evolution path $p_c$. Cumulative step-size adaptation uses the path $p_\sigma$. The update is cheap and needs no extra density calls.
- Adaptation stops when sampling starts. After that, the kernel is a fixed symmetric Gaussian proposal with a plain Metropolis accept step, so it satisfies detailed balance. This sidesteps the ergodicity questions of adaptive MCMC.
- With probability 0.05 a walker instead proposes a small isotropic step of scale $0.1/\sqrt{d}$. The choice does not depend on the state, so the mixture kernel stays symmetric. It helps a walker move when the learned scale is too large.
- If $C$ or $\sigma$ becomes non-finite or loses a positive diagonal, the state resets to $C = I$, $\sigma = 0.5$. Eigenvalues are floored at $10^{-12}$ before taking square roots.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each walker is a Metropolis chain with a fixed symmetric proposal during sampling. It leaves the target invariant and is exact in the limit of long run time. |
| Where it can break | The output is only 400 steps after a 600-step burn-in from $N(0, I)$. The code does not test for convergence. If the burn-in does not reach the typical set, or $C$ is poorly learned, the draws are biased or highly correlated. CMA-ES ranks by density, so $C$ tracks the shape of the upper part of the walker cloud and not the posterior covariance as such. |
| What the harness checks | No gradient calls. At most 80,000 density evaluations per target. No NaNs. At least 4 chains of 50 draws. The first and second halves of the walkers agree (SWD $\le 2.0$, mean difference $\le 2.5$). SWD to 1024 exact reference draws $\le 2.0$, mean error $\le 2.5$. Wall time $\le 10$ s. |
| Measured | The log records only the combined score and wall time (1.87 s). ESS per 1000 draws minus half the SWD is 7.16 held-in and 4.97 held-out. |

## Good to know

- It needs only batched $\log p$ values. Each target uses about 32,000 to 40,000 of the 80,000 allowed evaluations.
- All targets are Gaussian, rotated, with condition numbers 100 to 250 in 10 to 20 D. A single learned covariance is the right model for them. Nothing here tests non-Gaussian or multimodal targets.
- The proposal is local. It cannot jump between separated modes, and it gives no $\log Z$.
- SWD and mean error are in raw units, not posterior standard deviations. The gate limits of 2.0 and 2.5 are loose against these targets, whose largest standard deviation is about 3 to 4.
- The score counts ESS per draw, not per density evaluation. Each draw costs one evaluation per walker, so the two coincide here.

## Files

- `cma_mcmc.py`: the CMA-adapted sampler. This is the file the research loop edits.
- `harness.py`: the Gaussian targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
