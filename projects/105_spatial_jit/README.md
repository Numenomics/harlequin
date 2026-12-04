# 105 · Spatial tracing-JIT samplers

HMC whose step size is drawn at random around a tuned base value on every iteration, with a guard that rejects any trajectory whose energy error jumps. The planned bailout to a small-step integrator is not built.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 31.8 held-in / -3.60 held-out, baseline -2.34 / -3.88 |
| Score | Mean over targets of min-ESS per 1000 gradient evaluations, minus $0.5\times$ the mean SWD to reference draws, higher is better |

## The idea

A tracing JIT compiler runs a fast speculative version of the hot code, checks guards, and falls back to the slow interpreter when a guard fails. The sampler analogue is a large leapfrog step in the smooth bulk of the posterior and a small step in a funnel neck or along a narrow ridge, where a global step size would otherwise be set by the stiffest region. `program.md` plans a fast path, a guard, a reversible bailout to a step $K$ times smaller, and a forward-backward check that the reverse trajectory would choose the same path.

`run_chains` in `spatial_jit.py` builds a simpler version. Warmup runs 180 iterations of Nesterov dual averaging toward 75% acceptance and takes the base step $\epsilon_0$ as the geometric mean over chains. Sampling then runs 12 leapfrog steps per iteration with $\epsilon = \epsilon_0 e^{U}$, $U \sim \mathcal U[-0.45, 0.45]$, independent of the state. The guard tracks the largest one-step change in $H$ along the trajectory and rejects the proposal if it exceeds 2. No trajectory switches to a smaller step.

## Tricks

- The step-size law does not depend on the state. The kernel is then a mixture of fixed-step HMC kernels, each reversible, so the mixture is reversible too.
- The guard is symmetric. From $(q', -p')$ the leapfrog retraces the same states, so the reverse trajectory has the same per-step energy jumps and the same guard decision. Rejecting on the guard keeps detailed balance.
- Random step sizes vary the trajectory length, which helps against the periodic behaviour of fixed-length HMC. The program docstring credits this spread with the funnel gains.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each fixed-step HMC kernel with MH leaves the target invariant. A state-independent mixture of them and a reversible guard keep that property, so the chains converge to the posterior. |
| Where it can break | The mass matrix is the identity and the base step is one global value. In a funnel neck most large steps trip the guard or are rejected, so the chain stops moving there, and the region is under-sampled within a finite run with no alarm. |
| What the harness checks | Finite draws below $10^6$ in absolute value. SWD $\le 25$ on the funnels and $\le 5$ elsewhere, with mean error $\le 3.5$ per $\sqrt d$. On `rosenbrock_10d` only, chains 0 and 1 against chains 2 and 3 with SWD $\le 2.5$ and mean difference $\le 2.5$. At most 150,000 target calls, total wall time $\le 25$ s. |
| Measured | Best run (iter3): held-in min-ESS 34.8 per 1000 gradients, mean SWD 5.97. Held-out 0.79 per 1000 gradients, mean SWD 8.78. From 4 chains of 400 draws. |

## Good to know

- The gain does not carry over. Held-out ESS per gradient is 0.79 against 0.54 for the baseline, while held-in rose from 0.82 to 34.8.
- The code today is the later iter7 version with a jitter of $\pm 0.45$. It scored 28.3 held-in and -1.91 held-out, with held-in ESS 31.2 and held-out ESS 2.46. The status line reports the iter3 run with a jitter of $\pm 0.6$.
- `CountedTarget` records one call per vectorized batch over the 4 chains, so the gradient count in the score is a quarter of the per-chain work.
- The SWD is in raw units and the gates are loose: 25 for the funnels. The start-invariance check runs on one target only, and all chains start near the origin.
- `n_warmup` is ignored. The warmup length is fixed at 180 iterations of 8 leapfrog steps.

## Files

- `spatial_jit.py`: the sampler, `run_chains`. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
