# 107 · Straggler-proof asynchronous fleet

A simulated fleet of 32 MCMC workers whose step latency is 20 times higher in one region of the posterior. Each worker runs on its own clock to a shared deadline with no barrier, and continuous-time renewal weights remove the bias toward fast regions.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -2.47 held-in / +1.73 held-out, baseline -3.85 / -1.82 |
| Score | Mean harness-computed weighted ESS per metered simulated second minus $2\times$ the mean SWD to reference draws, higher is better |

## The idea

Waiting at a synchronous barrier for the slowest worker wrecks throughput when step cost depends on state location, such as heavy tails, funnel necks, or slow modes. Cutting off slow workers at a deadline without weighting causes survivorship bias because fast states complete up to 20 times more steps.

`run_straggler_fleet` in `async_straggler_pool.py` runs an on-clock warmup (12 rounds to estimate diagonal whitening location and scale, then 20 pure-HMC rounds to tune step size) where every warmup move charges its worker's clock through `latency_fn`. After freezing the step size, leapfrog count ($L \approx 1.6 / \epsilon$, capped at 20), and cluster-centered Independent-MH proposal, each worker advances asynchronously until its clock crosses `t_wall = 600`. A worker holding state $\theta$ for sojourn $\tau$ over $[t, t + \tau)$ records $(\theta, w)$ once with weight $w = (\min(t_{\mathrm{wall}}, t + \tau) - t) / \tau$, which is the exact continuous-time integral of $1/\tau$ over the remaining interval. By the renewal-reward theorem, normalizing these weights removes 20x state-dependent survivorship bias as $t_{\mathrm{wall}} \to \infty$ without duplicate grid copies.

## Tricks

- Each round permutes the states of all still-active workers before applying the frozen kernel. Because the product measure $\pi^{\otimes m}$ is permutation-invariant, no worker stalls in a slow mode or tail for the whole deadline while marginal invariance holds.
- Frozen-kernel transitions mix preconditioned HMC (70%), an Independent-MH jump from warmup-clustered Gaussian centers (14%), a scale-mixture random walk over $\{0.5, 1, 2, 4\}$ (11%), and reflection $z \to -z$ (5%).
- Finished workers stop calling `latency_fn` and target gradients. Active batches pad to powers of two up to 32 so JAX compiles at most 6 shapes while staying inside the 120,000-call `MeteredTarget` cap.
- `harness.py` ignores candidate-reported `ess` and `sim_wall`. It wraps `latency_fn` in `MeteredLatency` to enforce a true simulated wall-clock floor and computes weighted ESS as the minimum of unique-state Kish ESS and 32-block equal-weight batch-means ESS.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each transition kernel and the active-worker permutation leave $\pi$ invariant. Continuous-time renewal weighting removes state-dependent latency bias asymptotically as $t_{\mathrm{wall}} \to \infty$ (Tier 2, since finite-horizon burn-in bias remains). |
| Where it can break | Warmup runs on-clock for a fixed round count; on targets with severe curvature outside the initial $N(0, 2^2 I)$ sphere, chains that have not reached the typical set before freezing can still show finite-time bias. |
| What the harness checks | `MeteredTarget` calls $\le 120,000$ under `custom_vmap`. Normalized finite weights, no NaNs, metered simulated wall time at least half of `t_wall`, resampled SWD $\le 5$, mean error per $\sqrt{d}$ $\le 3$, straggler-region probability error $\le 0.12$ per target, and a 6-seed 4D Gaussian survivorship-bias check under 20x latency (`p_err <= 0.045`, `mu_err <= 0.12`). Total wall time $\le 25$ s. |
| Measured | Held-in: 1.40 weighted ESS per simulated second, mean SWD 1.94. Held-out: 2.55 ESS per simulated second, mean SWD 0.411. 6-seed survivorship check: tail probability error 0.015, mean error 0.042. Wall time 14.65 s. |

## Good to know

- The synchronous barrier baseline runs the same preconditioned HMC and random-walk kernels but waits for the slowest worker each round, giving 0.037 held-in and 0.032 held-out ESS per simulated second (38x and 80x slower than the asynchronous fleet).
- The straggler regions cover about 25% of posterior mass: outer radius quartile on `student_t_10d` and `rosenbrock_10d`, $\theta_0 > 1.5$ on `gmm_4mode_10d`, and upper quartile of $\theta_0$ on `eight_schools`.
- The sampler requires first-order gradients for HMC and $\log p$ for the Independent-MH, random-walk, and reflection steps.

## Files

- `async_straggler_pool.py`: the asynchronous renewal-weighted fleet (`run_straggler_fleet`). This is the file the research loop edits.
- `harness.py`: `MeteredTarget`, `MeteredLatency`, harness-computed weighted ESS, 6-seed survivorship-bias gate, and scoring. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
