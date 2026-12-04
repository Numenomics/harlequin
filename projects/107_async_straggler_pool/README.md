# 107 · Straggler-proof asynchronous fleet

A simulated fleet of 32 MCMC workers whose step time is 20 times longer in one region of the posterior. Each worker runs to a shared deadline on its own clock, and inverse-latency weights correct the bias toward fast regions.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -3.32 held-in / -1.37 held-out, baseline -4.01 / -1.00 |
| Score | Mean ESS per simulated second minus $2\times$ the mean SWD to reference draws, higher is better |

## The idea

Distributed systems avoid waiting at a barrier for the slowest worker, but in MCMC the slow workers are often slow because of where they are: in a heavy tail, a funnel neck or a separate mode. Cutting them off at a deadline then under-represents those regions. This is survivorship bias, the inspection paradox of anytime Monte Carlo.

`run_straggler_fleet` in `async_straggler_pool.py` gives each worker a clock that advances by the latency of its current state. The harness draws the latency as 0.5 plus an exponential with mean 0.5, times 20 inside the straggler region. Each worker records its current state at 600 fixed inspection times up to $T = 600$. A state inspected at a fixed time is seen with probability proportional to its sojourn, so the code weights each record by $1/\text{latency}$ of that sojourn. Every move is one of three MH kernels in a whitened space: HMC with 6 leapfrog steps (75%), a symmetric random-walk jump with a scale drawn from $\{0.5, 1, 2, 4\}$ (20%), or the reflection $z \to -z$ (5%).

## Tricks

- After each round the workers exchange whole states under a random permutation. The product target $\pi^{32}$ stays invariant, and no worker stays in the slow region for long.
- Warmup runs 22 rounds before the clock starts. It sets the whitening location and scale from the fleet's states and tunes the HMC step size toward 75% acceptance. The step size is fixed afterwards.
- The reflection and the scale-mixture jumps are symmetric proposals with an MH test. They give the fleet moves between separated modes and into heavy tails without gradient information.
- The workers start from antithetic pairs $\pm z$ of a $\mathcal N(0, 2^2 I)$ draw, so the starts are balanced around the origin.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each kernel leaves $\pi$ invariant, and so does the state exchange. If the inverse-latency weights exactly undo the length bias of clock inspection, the weighted records converge to $\pi$ as the deadline grows. |
| Where it can break | A $1/\text{latency}$ weight makes each completed move count about once, so the output is close to an equal-weight average of the states each worker visited before the deadline. How many moves a worker completes still depends on where it went, and the last sojourn of each worker is cut short. The weights correct this only approximately, and the harness tests it only through a tail-probability check. |
| What the harness checks | Normalized finite weights and finite positive ESS. After resampling 2,000 records: SWD $\le 5$ and mean error per $\sqrt d$ $\le 3$. The weighted probability of the straggler region within 0.12 of the reference value. At most 120,000 target calls, total wall time $\le 20$ s. |
| Measured | Best run (iter5): held-in ESS 0.434 per simulated second, mean SWD 1.88. Held-out 0.456 per second, SWD 0.912. |

## Good to know

- The SWD term dominates the score. The held-in SWD of 1.88 is close to the baseline's 2.01, and the held-out score of the best held-in run is below the baseline.
- The harness uses the ESS that the solver reports. The code computes it as the min-ESS of the unweighted inspection records, which repeat a state across consecutive grid points and ignore the weights.
- The code today appears to match iter4. The final logged run reproduces the iter4 scores exactly: -3.52 held-in and -0.961 held-out.
- The fleet is simulated. All workers move in lockstep in one vectorized batch, and only the recording follows the separate clocks. `CountedTarget` counts one call per batch of 32 workers.
- The straggler regions cover about a quarter of the mass: the outer radius quartile on `student_t_10d` and `rosenbrock_10d`, $\theta_0 > 1.5$ on `gmm_4mode_10d`, and the upper quartile of $\theta_0$ on `eight_schools`.

## Files

- `async_straggler_pool.py`: the fleet sampler, `run_straggler_fleet`. This is the file the research loop edits.
- `harness.py`: the latency model, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
