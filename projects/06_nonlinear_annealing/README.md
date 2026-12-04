# 06 · Non-linear annealing paths

Sequential Monte Carlo (SMC) along an annealing path from a broad Gaussian to the posterior, with ESS-adaptive temperature steps and random-walk moves shaped by the particle covariance.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.593 held-in / 0.209 held-out, baseline 0.236 / 0.175 |
| Score | Mean ESS ratio, minus $0.5 \times$ the spread of $\log \hat Z$ over 3 seeds, minus $0.2 \times$ mean SWD. Higher is better |

## The idea

Annealed SMC moves a particle cloud through a sequence $\pi_t$ from a reference $\pi_0$ to the posterior. At each step it reweights, resamples and applies MCMC moves that leave $\pi_t$ invariant. The product of the mean incremental weights estimates $Z$. The research brief asks for non-linear paths (q-paths, moment-matched bridges, escorted transport). The code does not build one. It uses the geometric path $\pi_t \propto \pi_0^{1-t} p^t$ with $\pi_0 = \mathcal{N}(0, 2^2 I)$, the same path as the baseline. The changes are in the schedule and the moves.

## Tricks

- The next temperature comes from bisection so that the conditional ESS of the new weights stays at 90% of the 256 particles. A small floor on the step size and a cap of 36 stages bound the run. If the cap is reached, the last stage jumps to $t = 1$.
- The rejuvenation is 6 random-walk Metropolis steps with proposal covariance $s^2 \hat\Sigma$, where $\hat\Sigma$ is the covariance of the resampled particles. This matches the proposal to the shape of the current cloud.
- The scale $s$ starts at $0.6/\sqrt{d}$ and is adjusted after each sweep: up by 8% if acceptance is above 0.35, down by 8% if below 0.15.
- The particles carry $\log \pi_0$ and $\log p$ separately, so the tempered density at any $t$ costs no new target evaluation.

## Guarantees

| | |
| :--- | :--- |
| In theory | With a fixed schedule and $\pi_t$-invariant moves, $\hat Z$ is unbiased and weighted averages are consistent as the number of particles grows. |
| Where it can break | The schedule and the proposal covariance are chosen from the particles, so the unbiasedness of $\hat Z$ holds only approximately. Random-walk moves cannot carry particles between separated modes once the path has split them, so mode weights fixed early on stay wrong. |
| What the harness checks | Normalized finite weights and finite $\log \hat Z$. $\hat Z$ over 3 seeds within 5 standard errors of the true $Z = 1$. Wall time $\le 20$ s. At most 50,000 target evaluations per run. |
| Measured | ESS ratio 1.000 on both splits. Spread of $\log \hat Z$ 0.382 held-in and 0.646 held-out. SWD 1.08 held-in and 2.34 held-out. The baseline had 0.993 and 0.678 for the spread and 1.34 and 2.43 for SWD. |

## Good to know

- The code resamples after every stage, including the last one, so the returned weights are always uniform. The ESS term is therefore always 1 and adds nothing to the comparison.
- The $\hat Z$ gate uses 3 replicates and a 5-sigma tolerance with a standard error estimated from those 3 values. It is easy to pass.
- SWD is in raw coordinates and is computed on resampled particles. The harness does not check the mode weights on the mixture targets.
- The method needs only $\log p$, no gradients. It gives $\log Z$.
- The held-in gain is mostly the $\log \hat Z$ spread, which fell from 0.99 to 0.38.

## Files

- `bridge.py`: the SMC sampler. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
