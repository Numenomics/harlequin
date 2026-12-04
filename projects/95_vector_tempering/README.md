# 95 · Per-datum vector-temperature annealing

Sequential Monte Carlo (SMC) tempering for regression posteriors with outliers, meant to give each data point its own temperature. The code is still the baseline: SMC with one scalar temperature on a fixed schedule.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 0.678 held-in / 0.031 held-out |
| Score | Mean ESS fraction of the final weights minus 0.5 × std of $\log \hat Z$ over 3 seeds minus 0.2 × mean SWD, higher is better |

## The idea

Scalar tempering anneals $p_0(x) \, L(x)^{\beta}$ with $\beta$ from 0 to 1. With conflicting data, a few outliers dominate the incremental weights and force small steps. The brief asks for a vector $\beta \in [0, 1]^N$, one entry per datum. Clean points would advance first and outliers gently, with each $\Delta\beta$ chosen to keep the conditional ESS (CESS) high, until every $\beta_n = 1$. None of that is built yet. The harness already accepts a vector $\beta$ in `tempered_log_prob_and_grad`.

The baseline starts 256 particles from the prior and uses the fixed schedule $\beta_t = (t/15)^2$ for $t = 0, \dots, 15$. At each step it reweights by $\Delta\beta \sum_n \log L_n$, adds the log mean weight to $\log \hat Z$, resamples when needed and moves the particles.

## Tricks

- Systematic resampling fires only when the ESS drops below 65% of the particle count. Otherwise the weights carry over.
- Each temperature gets 3 vectorized MALA steps that leave $p_0 L^{\beta_t}$ invariant. The step size is fixed at $0.25/\sqrt d$.
- Nothing further is built. There is no per-datum temperature, no adaptive schedule and no step-size tuning.

## Guarantees

| | |
| :--- | :--- |
| In theory | Tempered SMC with invariant MCMC moves gives an unbiased estimate of $Z$, and its weighted particles are consistent as the number of particles grows. |
| Where it can break | The schedule is fixed. If one step of $\beta$ is too large, the weights collapse onto a few particles. Three short MALA steps may not restore diversity. The estimate of $Z$ stays unbiased, but its variance grows. The std of $\log \hat Z$ on `outlier_reg_6d` is 1.63. |
| What the harness checks | Final $\beta$ equal to 1. Finite, normalized weights, no NaNs. Per seed, on resampled particles, SWD $\le 1.5$ and mean error $\le 0.8$ per $\sqrt d$. Per target, $\lvert \overline{\log \hat Z} - \log Z \rvert \le \max(1.0, 3\,\mathrm{std} + 0.3)$. At most 120,000 evaluations per target, wall $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.808, std of $\log \hat Z$ 0.243, mean SWD 0.041. Held-out: ESS fraction 0.890, std 1.629, SWD 0.221. Wall 0.96 s. |

## Good to know

- The likelihood is Gaussian and the model is linear, so every posterior is exactly Gaussian. The outliers shift its mean. They do not change its covariance, and it keeps a single mode.
- The reference $\log Z$ and draws come from importance sampling with 40,000 prior draws. They are not closed-form, even though they could be.
- ESS is measured on the final weights only. The code resamples to uniform weights whenever the ESS falls below 65%, so the final ESS fraction is at least 0.65 by construction. It says nothing about weight collapse earlier in the run.
- The $\log Z$ gate is loose. A bias up to 1.0 always passes, and a noisy estimator gets a wider tolerance.
- The method needs per-datum log-likelihoods and gradients of the tempered density.

## Files

- `vector_tempering.py`: the SMC sampler. This is the file the research loop edits.
- `harness.py`: the regression targets, reference, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
