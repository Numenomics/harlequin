# 42 · Fractional Langevin and Lévy-flight samplers

An independence Metropolis-Hastings sampler whose proposal is a heavy-tailed Student-t (or a Student-t mixture over found modes), fitted from a short MALA pilot.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 202 held-in / 272 held-out, baseline 5.8 / 1.2 |
| Score | Min-ESS per 1000 density evaluations $- 0.5 \cdot$ SWD, higher is better |

## The idea

Gaussian-increment MALA (the baseline) rarely proposes a tail excursion on a heavy-tailed target and rarely crosses between separated modes. The brief points at Lévy-flight and fractional Langevin proposals. The code uses the simplest member of that family: global jumps from a Student-t, which has polynomial tails, with an exact MH correction.

`run_levy_sampler` runs 8 short MALA chains (150 steps, first 50 dropped) to learn the shape of the target. If the chain endpoints are spread more than 4 times the within-chain scale, it polishes each endpoint by gradient ascent, merges modes closer than 2.0, and builds a mixture. One mode gives a single $t_{2.5}$ proposal centered at the pilot mean, with scale matrix $13 \cdot \frac{\nu - 2}{\nu}$ times the pilot covariance. Two or more modes give an equal-weight mixture of $t_{16}$ components at the modes, plus a broad $t_{2.5}$ defensive component with weight about 0.05. The 4 main chains then run independence MH with this frozen proposal.

## Tricks

- The proposal is fitted only from the pilot and is frozen before the main chains start. The returned chains are a plain independence sampler with a fixed proposal, so adaptation does not break invariance.
- The pilot underestimates the scale of a heavy-tailed target. The factor 13 on the covariance makes up for that, so the proposal tails dominate the target tails.
- The mixture components get equal weight, whatever the target weights are. The MH ratio corrects the weights, and equal weights make jumps to light modes frequent.
- The defensive $t_{2.5}$ component keeps the proposal density positive and heavy-tailed everywhere, including near any mode the pilot missed.

## Guarantees

| | |
| :--- | :--- |
| In theory | Independence MH leaves the target invariant for any proposal with full support. If $p/q$ is bounded the chain is uniformly ergodic. |
| Where it can break | A mode the pilot missed is reached only through the defensive component, with weight about 0.05, so the chain can under-weight it for a long time without any signal. A proposal with lighter tails than the target makes $p/q$ unbounded and the chain sticks in the tails. |
| What the harness checks | No NaNs, chain shape, at most 50,000 density evaluations per target, SWD $\le 2.5$ and mean error (norm over $\sqrt d$) $\le 2.5$ (`gate_asymptotic_exact`), wall time $\le 10$ s. |
| Measured | Held-in: 202 min-ESS per 1000 evaluations, SWD 0.53. Held-out: 272 min-ESS per 1000 evaluations, SWD 0.12. 4 chains of 500 draws, against 2048 cached reference draws. |

## Good to know

- The held-in target `student_t_10d` is itself a $t_{2.5}$ with a Toeplitz scale matrix, so the unimodal proposal comes from the same family as the target. That is the best case for an independence sampler.
- The held-out target `gmm_4mode_10d` has 4 Gaussian modes. Its score depends on all 4 modes being found by the 8 pilot chains.
- SWD is in raw target units. On a $t_{2.5}$ target it is dominated by a few tail draws, and min-ESS is unstable because the fourth moment is infinite.
- The ESS rate counts every evaluation, including the pilot and the mode search. It needs gradients for the pilot and the mode search only. It gives no $\log Z$.

## Files

- `levy_sampler.py`: the pilot, the proposal fit and the independence chains (`run_levy_sampler`). This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
