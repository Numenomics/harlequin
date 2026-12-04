# 93 · Deterministic chaotic-billiard thermostat samplers

An MCMC sampler meant to replace per-step random numbers with deterministic chaotic mixing. The code is still the baseline: ordinary randomized Hamiltonian Monte Carlo (HMC).

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 0.021 held-in / -0.359 held-out |
| Score | Mean minimum ESS per 1000 target evaluations minus 0.5 × mean SWD, higher is better |

## The idea

The brief asks for a sampler that uses a random seed once and then runs deterministically. Momentum would be refreshed by a chaotic map (an Arnold cat map or baker's map on auxiliary torus variables, pushed through the inverse normal CDF) or by Sinai-billiard reflections. The Metropolis-Hastings test would use a chaotic quasi-uniform variable. The posterior marginal must stay exactly invariant. None of that is built yet.

The baseline is the same HMC as in project 90. Each iteration draws a fresh $N(0, I)$ momentum from a pseudo-random generator, runs 6 leapfrog steps and accepts with the usual energy-error test.

## Tricks

- The leapfrog step is a vector $\epsilon \, s$, with $s$ the per-coordinate standard deviation of the warmup draws. That is HMC with the diagonal mass matrix $\operatorname{diag}(s^{-2})$. $s$ is set once, at 75% of warmup, from the second half of the warmup draws so far, clipped to $[0.05, 10]$.
- During warmup $\epsilon \leftarrow \epsilon \, e^{0.05(a - 0.65)}$, with $a$ the 0 or 1 acceptance, which aims at 65% acceptance. Both $\epsilon$ and $s$ are frozen after warmup.
- Nothing further is built. Every refreshment and every accept test still uses the pseudo-random generator.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a fixed step size and mass matrix leaves the posterior invariant. Draws are exact in the limit of long run time. |
| Where it can break | Short warmup (150 iterations) and a diagonal preconditioner on a rotated, ill-conditioned Gaussian or a curved Rosenbrock target leave slow directions. A deterministic replacement would add a further risk: a chaotic map that mixes poorly gives biased draws, and nothing in the code would flag it. |
| What the harness checks | No NaNs, draws within $\pm 10^6$. SWD $\le 8.0$ on `ill_cond_gaussian_100d` and $\le 5.0$ elsewhere, mean error $\le 3.5$ per $\sqrt d$, against cached reference draws. At most 150,000 evaluations per target, wall $\le 15$ s. |
| Measured | Held-in: 1.20 ESS per 1000 evaluations, mean SWD 2.35. Held-out: 0.457 ESS per 1000 evaluations, SWD 1.63. 4 chains of 250 draws. Wall 6.8 s. |

## Good to know

- The harness does not check that the sampler is deterministic or that it avoids a random generator. The zero-PRNG goal in the brief is not enforced.
- The held-in mean SWD of 2.35 is above 2.0, the default `T2` limit in `shared/gates.py`. The limit here is 5.0 per target.
- SWD is in the target's own units. `student_t_10d` has 2.5 degrees of freedom, so a finite sample of its heavy tails can inflate SWD.
- Each iteration costs 6 gradient evaluations, about 9600 per target in all.
- The sampler is local and gives no estimate of $\log Z$. It needs gradients of $\log p$.

## Files

- `chaotic_billiard.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the run settings, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
