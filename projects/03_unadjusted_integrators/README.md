# 03 · Unadjusted non-reversible integrators

An unadjusted underdamped Langevin sampler (BAOAB splitting) with a diagonal preconditioner, run on a budget of 2,000 gradient evaluations per target.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -1.06 held-in / -2.04 held-out, baseline -1.23 / -2.05 |
| Score | Minus the mean sliced Wasserstein distance (SWD) to reference draws, higher is better |

## The idea

With very few gradient evaluations there is no room for a Metropolis correction. The question is which unadjusted discretization of Langevin dynamics gives the least bias for a fixed number of gradients. The baseline is the overdamped unadjusted Langevin algorithm (ULA). `integrator.py` uses underdamped Langevin with the BAOAB splitting: half kick, half drift, an Ornstein-Uhlenbeck refresh of the velocity, half drift, half kick. The momentum is only partly refreshed in each step, so the chain keeps moving in one direction for several steps.

The run uses 4 chains of 499 steps with step size $h = 0.011$ and friction $\gamma = 1.4$. The first 120 steps are burn-in and are discarded.

## Tricks

- BAOAB needs one new gradient per step. The gradient computed for the closing half kick is reused by the opening half kick of the next step. 4 chains times 500 gradients uses the 2,000 budget exactly.
- A diagonal inverse mass comes from an exponential moving average of the squared gradients over the first 100 steps. It is blended 70/30 with the identity, clipped to $[0.5, 2]$ and then frozen, so the sampling phase uses a fixed kernel.
- The velocity is kept in preconditioned units. The O step draws its noise with standard deviation $\sqrt{M^{-1}}$, which matches the kick $M^{-1}\nabla \log p$.
- Gradients are clipped to $\pm 100$ to keep the explicit integrator from blowing up on stiff targets.

## Guarantees

| | |
| :--- | :--- |
| In theory | BAOAB has an invariant measure whose bias in configuration space shrinks as $O(h^2)$. The draws are never exact at a fixed $h$. |
| Where it can break | The bias is silent: no accept step reports it. Gradient clipping adds a further bias wherever $\lvert \nabla \log p \rvert > 100$. The total integration time per chain is about 5.5 time units, so slow-mixing targets are not explored. |
| What the harness checks | Runs at step-size scales 0.8, 1.0 and 1.2 must all give finite draws with $\lvert x \rvert \le 10^6$. At most 2,000 gradient evaluations per run. Wall time $\le 20$ s. Only the run at scale 1.0 is scored. No accuracy gate. |
| Measured | SWD 1.06 held-in and 2.04 held-out. The ULA baseline had 1.23 and 2.05. |

## Good to know

- SWD here is in raw coordinates, not in posterior standard deviations.
- The held-out score did not move. The gain is on the held-in targets only.
- The step-size gate only checks that the draws stay finite and bounded. It does not compare the three runs with each other.
- The sampler is local and starts every chain at $\mathcal{N}(0, 0.5^2 I)$. It needs gradients only and gives no $\log Z$ and no failure signal.
- The final run took 16.5 s of the 20 s wall budget, against 6.2 s for the baseline.

## Files

- `integrator.py`: the BAOAB sampler. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
