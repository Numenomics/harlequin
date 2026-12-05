# 24 · Active truncated simulation-based inference

A three-round Truncated Sequential Neural Posterior Estimation (TSNPE) loop that draws rounds 2 and 3 from the truncated prior via rejection sampling and fits a normalized conditional Gaussian mixture by EM within 2,000 simulator calls.

| | |
| :--- | :--- |
| Output | Posterior samples and exact normalized $\log q$ from a $K$-component Gaussian mixture (`tractable_density`) |
| Exactness tier | `T5`, frequentist coverage only |
| Status | PoC. Score -0.0716 held-in / -0.1989 held-out, baseline -0.1179 / -0.4250 |
| Score | $-(\text{SWD} + 0.5 \cdot \text{mean error})$ against an importance-sampled reference posterior, higher is better |

## The idea

In simulation-based inference the likelihood is unavailable, and only forward simulations $x \sim p(x \mid \theta)$ can be drawn. Truncated sequential NPE (Deistler et al., 2022) focuses later rounds on parameters inside the high-posterior-density (HPD) region $\mathcal{S}_r$ of the previous round's posterior at $x_{\text{obs}}$, drawing from the truncated prior $\tilde p_r(\theta) \propto p(\theta)\mathbb{I}[\theta \in \mathcal{S}_r]$. Because $p(\theta)/\tilde p_r(\theta)$ is constant on $\mathcal{S}_r$, unweighted conditional density estimation on simulations inside $\mathcal{S}_r$ targets the exact posterior on $\mathcal{S}_r$ without proposal-shift bias.

`fit_tsnpe` in `sbi_loop.py` fits a normalized $K$-component conditional Gaussian mixture (`_ConditionalGMM`) via weighted EM (`_fit_conditional_gmm`), where each component has conditional mean $\Phi(x) W_k$ on degree-2 polynomial features and full covariance $\Sigma_k$. Round 1 draws 700 parameters from `prior_sample_fn` and fits a 3-component amortized conditional GMM (`global_cgmm`), which is returned as `global_estimator` for TARP coverage. Rounds 2 and 3 draw 650 parameters each from the truncated prior using `_sample_truncated_prior` and refit the conditional GMM on all simulations inside the active support $\mathcal{S}_r$.

## Tricks

- `_sample_truncated_prior` performs exact rejection sampling from `prior_sample_fn` against the nested HPD support $\mathcal{S}_r = \{\theta : \log q_j(\theta \mid x_{\text{obs}}) \ge \tau_j \text{ for } j < r\}$. Thresholds $\tau_r$ are set at the 0.5% and 1.0% quantiles of 2,000 draws from $q_{r-1}(\theta \mid x_{\text{obs}})$ (99.5% then 99.0% HPD regions).
- Pooling all prior-drawn simulations and filtering to `_in_support(th_cat)` keeps every simulation consistent with the truncated prior $\tilde p_r(\theta)$ while reusing valid draws from earlier rounds.
- Rounds 2 and 3 apply Gaussian kernel weights in observation space (`_local_weights`, bandwidth at the 55th then 40th percentile of $\lVert x - x_{\text{obs}} \rVert$, floor 0.18). Because these weights depend only on $x$ and not on $\theta$, they localize the polynomial fit around $x_{\text{obs}}$ without distorting $p(\theta \mid x_{\text{obs}})$.
- `_fit_conditional_gmm` initializes responsibilities with weighted k-means++ on single-component ridge residuals and runs 25 EM iterations (3 components in rounds 1 and 2, 4 components in round 3) with ridge regularization scaled by effective component weight.
- At the end of round 3, `post_samples` are drawn directly from `_GaussianMixture.sample` and `log_q` is evaluated by `_GaussianMixture.log_prob` on those same samples, so $\log q$ is exact and normalized to 1.

## Guarantees

| | |
| :--- | :--- |
| In theory | Inside the HPD support $\mathcal{S}_r$, truncated-prior rejection sampling preserves exact Bayes proportionality with zero proposal-shift bias. Any posterior mass cut off outside $\mathcal{S}_r$ (at most 0.5% to 1.0% under $q_{r-1}$ if well-fitted) is omitted. `_GaussianMixture` is an exact normalized density matching `post_samples`. |
| Where it can break | If round 1 misses a separated mode, the HPD truncation in round 2 can exclude it permanently. Degree-2 polynomial conditional means and 4 Gaussian components can underfit sharply non-Gaussian or higher-dimensional posteriors. |
| What the harness checks | 90% TARP coverage in $[0.80, 0.99]$ on `global_estimator` (120 prior calibration draws, one random projection each), at most 2,000 simulator calls, finite `samples` and `log_q`, wall time $\le 15$ s. |
| Measured | SWD 0.0526 held-in and 0.1869 held-out. TARP coverage 0.900 held-in and 0.917 held-out. Wall time 0.43 s. |

## Good to know

- The harness evaluates TARP coverage on the amortized Round 1 `global_estimator`, which is separate from the Round 3 localized posterior `post_samples` scored by SWD and mean error.
- All three benchmark simulators (`gaussian_linear_2d`, `nonlinear_slcp_2d`, `two_moons_sbi_2d`) are 2-dimensional with additive Gaussian noise.
- Rejection sampling from `prior_sample_fn` is fast in 2D, taking well under a second total, though acceptance rates would drop in high dimensions if the posterior occupies a tiny fraction of prior volume.
- The method requires only a forward simulator and prior sampler, with no likelihood or gradient calls.

## Files

- `sbi_loop.py`: the 3-round TSNPE loop and conditional GMM estimator (`fit_tsnpe`). This is the file the research loop edits.
- `harness.py`: the three simulators, reference posteriors, simulator budget, TARP coverage check, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
