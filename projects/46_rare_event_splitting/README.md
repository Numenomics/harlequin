# 46 · Rare-event and tail-splitting samplers

An estimator for tail probabilities $P(g(\theta) > c) \approx 10^{-4}$ under a Gaussian prior: subset simulation finds the rare region, then cross-entropy importance sampling estimates the probability.

| | |
| :--- | :--- |
| Output | Weighted particles with a probability estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.0038 held-in / -0.0067 held-out, baseline -0.22 / -0.041 |
| Score | $-\text{mean}\,\lvert \log_{10}(\hat p / p) \rvert$ over 8 seeds, higher is better, 0 is perfect |

## The idea

Plain Monte Carlo needs about $10^6$ draws to see a $10^{-4}$ event a hundred times. The baseline uses importance sampling from an inflated Gaussian, which helps little. `run_tail_splitting` works in two stages.

Stage A is adaptive subset simulation (Au and Beck): 800 prior draws, then a sequence of levels, each the 80% quantile of $g$ among the current particles, so each conditional probability is about $p_0 = 0.2$. Survivors are resampled and moved by 3 preconditioned Crank-Nicolson (pCN) steps that accept a proposal only if it stays above the level. The mean of the final elite particles becomes the start point for stage B.

Stage B is the cross-entropy (CE) method. Three rounds fit a Gaussian proposal $q$ to the top 10% of draws by $g$, weighted by $p/q$, with smoothing factor 0.7 against the previous fit. A final batch from $q$, sized to use the rest of the 50,000 evaluation budget, gives $\hat p = \frac1N \sum_i \frac{p(\theta_i)}{q(\theta_i)} \mathbf 1[g(\theta_i) > c]$.

## Tricks

- pCN with step $\beta$ leaves the $\mathcal N(0, I)$ prior invariant, so accepting exactly when $g > \text{level}$ is a valid MH step for the prior restricted to the level set. It needs no density ratio. $\beta$ shrinks when acceptance is below 0.2 and grows above 0.6.
- The final estimate uses fresh draws from a proposal fitted on earlier draws, so it is unbiased given that proposal. The subset-simulation product of conditional probabilities is biased for finite $n$ and is used only as a fallback.
- The CE covariance is regularized: $10^{-3} I$ is added, diagonal entries are clipped to $[0.05, 25]$, and 30% of the weight goes to the clipped diagonal. This keeps $q$ from collapsing onto a few elites.
- The prior log-density is free. Only `score_fn` counts against the budget.

## Guarantees

| | |
| :--- | :--- |
| In theory | The final IS estimate is unbiased whenever $q > 0$ wherever $p \cdot \mathbf 1[g > c] > 0$, which a Gaussian $q$ satisfies. Its variance is small when $q$ is close to the prior conditioned on the event. |
| Where it can break | A single Gaussian $q$ fits one region. If the event set has several separated parts, CE can center on one, and the estimate then stays unbiased but with heavy-tailed weights. A typical run can then underestimate $\hat p$ by a large factor. |
| What the harness checks | No NaNs, finite positive $\hat p$, normalized weights, at most 50,000 `score_fn` evaluations per run, replicate mean within 4 standard errors of $p$ over 8 seeds (`gate_finite_unbiased`), every seed within 1.5 decades of $p$, wall time $\le 10$ s. |
| Measured | Mean $\lvert\log_{10}\rvert$ error 0.004 held-in and 0.007 held-out. Mean relative error 0.9% held-in and 1.5% held-out. |

## Good to know

- Both events are single connected regions: a half-space $\theta^\top u > c$ (`norm_8d_tail`) and the outside of a sphere (`chi2_10d_tail`). The true $p$ is $10^{-4}$ in both. A Gaussian CE proposal is close to optimal for the half-space.
- The returned particles are the final IS batch with weights $\propto p/q$ over all draws, not only the hits. The weighted cloud approximates the prior, not the prior conditioned on the event. The harness checks only that the weights are finite and normalized.
- It needs the prior density and evaluations of $g$ only, no gradients. The output is a probability estimate, not $\log Z$ of a posterior.

## Files

- `tail_splitting.py`: subset simulation, the CE fit and the final IS estimate (`run_tail_splitting`). This is the file the research loop edits.
- `harness.py`: the rare-event targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
