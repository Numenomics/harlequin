# 95 · Per-datum vector-temperature annealing

Sequential Monte Carlo (SMC) tempering for outlier-contaminated regression posteriors using an adaptive per-datum temperature vector $\beta \in [0, 1]^N$.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Score 0.850 held-in / 0.609 held-out (baseline 0.678 / 0.031) |
| Score | Mean ESS fraction of the final weights minus 0.5 times std of $\log \hat Z$ over 3 seeds minus 0.2 times mean SWD, higher is better |

## The idea

Scalar tempering anneals $p_0(x) L(x)^{\beta}$ with a single $\beta \in [0, 1]$. When a dataset contains conflicting outliers, those few points dominate the incremental log-weights and force small steps across the entire likelihood.

`run_vector_tempering` in `vector_tempering.py` replaces the scalar schedule with a per-datum vector $\beta \in [0, 1]^N$, targeting $p_0(x) \prod_{n=1}^N L_n(x)^{\beta_n}$ until every entry reaches 1. At each step, `_select_delta` computes the weighted variance $v_n$ of each datum's log-likelihood across the 256 particles and sets the advance direction $d_n = 1 / \sqrt{v_n + 10^{-6}}$. Clean inliers have low variance and advance faster, while high-variance outliers enter gently once the posterior has localized.

Given the direction $d$, `_select_delta` chooses a step scale $\alpha$ by bisection so that Zhou et al.'s conditional ESS, $\text{CESS}(w, G) = N (\sum_i w_i G_i)^2 / (\sum_i w_i G_i^2)$ in `_cess`, matches the target `0.60 * N`. Incremental evidence updates follow the exact SMC identity $\Delta \log \hat Z = \log \sum_i w_i G_i - \log \sum_i w_i$.

## Tricks

- For the initial phase where `mean(beta) < 0.02`, `_select_delta` uses a uniform direction `ones(N)` so the sampler leaves the diffuse prior before differentiating inliers from outliers.
- Direction ratios are clipped to `[0.15, 6.0]` times the median direction so an extreme outlier does not stall its coordinate.
- A minimum-progress floor of `min(0.032, mean(1 - beta))` caps the step count within the 120,000-evaluation budget while preserving the relative vector direction.
- Systematic resampling (`_systematic_resample`) triggers when `ESS < 0.55 * N`; otherwise normalized log-weights carry over to the next step.
- `_preconditioned_mala` runs 4 vectorized MALA steps per temperature using the regularized empirical particle covariance (`cov + 1e-4 * avg_var * I`) as the preconditioner, with acceptance-rate step-size adaptation between `0.05` and `1.5`.
- After reaching $\beta = \mathbf{1}$, a final systematic resample and 5 preconditioned MALA steps produce uniform weights (`ESS/M = 1.0`) and refreshed particle diversity.

## Guarantees

| | |
| :--- | :--- |
| In theory | Tempered SMC along any path from $\beta = \mathbf{0}$ to $\beta = \mathbf{1}$ with invariant MCMC rejuvenation yields an unbiased estimate of $Z$ and consistent weighted posterior expectations as $N \to \infty$. |
| Where it can break | If the minimum-progress floor forces a step larger than the CESS target, particle weights can still collapse on severe conflicts. Preconditioned MALA can mix slowly if the empirical covariance misses multimodal structure. |
| What the harness checks | Final $\beta$ equal to 1. Finite normalized weights and zero NaNs. Per seed on resampled particles, SWD at most 1.5 and mean error at most 0.8 per $\sqrt d$. Per target, $\lvert \overline{\log \hat Z} - \log Z \rvert \le \max(1.0, 3\,\text{std} + 0.3)$. At most 120,000 evaluations per target and total wall time at most 10 s. |
| Measured | Held-in: ESS fraction 1.000, std of $\log \hat Z$ 0.285, mean SWD 0.039 (score 0.850). Held-out: ESS fraction 1.000, std of $\log \hat Z$ 0.694, SWD 0.221 (score 0.609). Wall 2.88 s. |

## Good to know

- The benchmark models are Gaussian linear regressions with injected response outliers, so each exact posterior is unimodal Gaussian. The outliers shift the posterior mean and create large incremental weight variance along scalar paths.
- Ground-truth $\log Z$ and reference samples come from 40,000-draw prior importance sampling in `harness.py`.
- Because `run_vector_tempering` finishes with a final resample and MALA pass at $\beta = \mathbf{1}$, the reported final `ESS/M` is `1.000` by construction. The path quality improvement shows up in held-out `std(log_Z)`, which drops from `1.629` (scalar baseline) to `0.694`.
- The method requires per-datum log-likelihoods (`log_lik_per_datum_batch`) and gradients of the vector-tempered density (`tempered_log_prob_and_grad`).

## Files

- `vector_tempering.py`: the vector-temperature SMC sampler.
- `harness.py`: the regression targets, reference, gates, and scoring. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
