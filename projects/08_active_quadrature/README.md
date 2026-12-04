# 08 · Active posterior quadrature with control variates

Posterior means, variances, 95% quantiles and $\log Z$ from at most 1,000 target evaluations: a Laplace mixture found by multi-start optimization, warped Sobol points, self-normalized importance sampling and Stein control variates.

| | |
| :--- | :--- |
| Output | Expectations without samples (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -5.43 held-in / -3.78 held-out, baseline -14.8 / -7.73 |
| Score | Minus the summed RMSE of mean, variance and q95 plus $0.1 \times \lvert \log \hat Z \rvert$ error, higher is better |

## The idea

With 1,000 evaluations, plain Monte Carlo is too noisy and a single Gaussian proposal misses modes. `quadrature.py` spends part of the budget on finding where the mass is, builds an importance proposal there, and then cuts the variance of the estimates with control variates. The title says "active" quadrature. The code has no Bayesian-quadrature model and does not pick points one at a time. All sample points come from one fixed proposal.

The steps are: 96 scrambled Sobol probes in the box $[-8, 8]^d$ (128 when $d > 12$); L-BFGS from the best probes, one middle probe and the origin; clustering of the end points into modes; a central-difference Hessian at each mode; a Gaussian mixture with weights $\propto p(\text{mode})\,\lvert\Sigma\rvert^{1/2}$ and covariances inflated by $1.3^2$; scrambled Sobol points pushed through that mixture; one batched value-and-gradient call for all of them.

## Tricks

- The Sobol sequence has $d + 1$ dimensions. The first coordinate assigns the mixture component by stratification, and the rest go through the Gaussian inverse CDF. This keeps the low-discrepancy structure inside each component.
- Stein control variates use the scores that the sampling step already returned. Two functions per coordinate, $\partial_i \log p$ and $1 + x_i\,\partial_i \log p$, have mean zero under $p$. A weighted regression of $f$ on them gives the estimate as its intercept. It is used only when it cuts the weighted residual variance by at least 2% and the importance ESS is at least $\max(24, 1.5(2d + 1))$.
- Modes more than 12 log-density units below the best one are dropped, and the log-determinant term in the mixture weights is capped at $\pm 50$, so a bad Hessian at a spurious mode cannot take over the mixture.
- 320 evaluations are held back. If the importance ESS falls below $\max(16, 0.02 n)$, the code tries a fallback: untuned NUTS (blackjax, step size 0.25, unit mass) from the best mode, then Stein control variates on its draws. If NUTS runs out of budget before the scores of its draws can be computed, the fallback returns nothing and the importance estimates stand.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with a fixed proposal that covers $p$ is consistent. Stein control variates have mean zero under $p$, so they leave the limit unchanged. |
| Where it can break | A mode not found by L-BFGS gets little proposal mass and is underweighted with no warning. When the ESS is low, weights are capped at $1/(0.02 n)$, which biases the estimates. $\log \hat Z$ is clipped to $[-5, 5]$. |
| What the harness checks | At most 1,000 target evaluations, value-and-gradient calls included. Finite mean, variance, q95 and $\log Z$, each with $\lvert x \rvert \le 10^6$. Wall time $\le 20$ s. No accuracy gate. |
| Measured | Loss 5.43 held-in and 3.78 held-out, against 14.75 and 7.73 for the 512-point Sobol importance-sampling baseline. The log does not split the loss into its terms. |

## Good to know

- The clip of $\log \hat Z$ to $[-5, 5]$ bounds the $\log Z$ term of the loss. All four targets have true $\log Z = 0$, so the clip can only help the score.
- The NUTS fallback calls the private `_metered_lp` attribute of the metered target. The log does not show on which targets the fallback ran.
- If the fallback does not trigger, the 320 reserved evaluations go unused.
- The method needs gradients. It finds separated modes only if a Sobol probe lands in their basin. It returns $\log Z$.
- RMSE terms are in raw coordinates, and the variance term grows with the scale of the target.

## Files

- `quadrature.py`: the estimator. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
