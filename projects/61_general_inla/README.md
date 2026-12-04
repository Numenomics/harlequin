# 61 · Black-box generalized INLA

A nested Laplace approximation (INLA) that works from a black-box log-density and its gradient, and returns marginal means, variances and 5% and 95% quantiles for hierarchical models.

| | |
| :--- | :--- |
| Output | Marginal moments and quantiles without samples (`functional`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score $-0.077$ held-in / $-0.063$ held-out, baseline $-7.02$ / $-1.43$ |
| Score | Minus the sum of mean, variance and tail-quantile errors, each a Euclidean norm divided by $\sqrt d$. Higher is better. |

## The idea

A single Laplace fit at the joint mode fails on hierarchical posteriors. The joint mode of a scale hyperparameter sits far from its marginal mass, and the posterior is skewed in it. INLA splits the parameters into a few hyperparameters $\theta$ and a latent field $x$. For each $\theta$ it fits a conditional Laplace approximation of $p(x \mid \theta, y)$ and uses it to get the integrated log-posterior $g(\theta) = \log p(\theta, x^*(\theta)) - \tfrac12 \log\det H_{xx}(\theta)$. It then integrates over $\theta$ numerically.

`fit_general_inla` has no model structure to go on. It finds the joint mode with L-BFGS-B, takes a finite-difference Hessian there, and calls the $k = 2$ coordinates with the largest Laplace variance the hyperparameters. Everything else is latent. It maximizes $g(\theta)$, puts a Gauss-Hermite product grid over $\theta$, and reports each marginal as a weighted mixture over the grid nodes.

## Tricks

- The grid is centred on the mode of $g(\theta)$. The joint mode only seeds that search. The $-\tfrac12 \log\det H_{xx}$ volume term moves the marginal mode of a scale parameter away from the joint mode, and that shift is what the baseline missed.
- The grid is built in two passes. A $5 \times 5$ pilot grid gives a weighted mean and covariance of $\theta$. A $7 \times 7$ grid is then laid at that mean with the pilot covariance times 1.4. The node weights are Gauss-Hermite weights times $e^{g(\theta)}$ over the Gaussian proposal density, normalized to sum to one.
- The grid order shrinks to fit the 5000-call budget. The nodes are visited along a greedy nearest-neighbour path so each inner L-BFGS-B solve starts from the previous conditional mode.
- Latent marginals are Gaussian mixtures over the nodes, and their quantiles come from inverting the mixture CDF on a 4001-point grid. Each component mean is shifted by $\tfrac12 f''' \sigma^4$, with the third derivative $f'''$ along each latent axis taken once at the marginal mode and reused at every node. That mean shift is the only skew correction for latent coordinates.
- Hyperparameter quantiles come from a Cornish-Fisher expansion of the weighted node moments, with skew clipped to $[-1.8, 1.8]$ and excess kurtosis to $[-1.5, 8]$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Nested Laplace is exact when $p(x \mid \theta, y)$ is Gaussian and the $\theta$ quadrature converges. Otherwise it keeps a gap from the Gaussian conditional, which the `T4` tier states. |
| Where it can break | The hyperparameters are picked by variance at the joint mode. If those are not the coordinates that set the latent scale, the conditionals are far from Gaussian and the error is silent. With $k = 2$, any further hyperparameters are treated as latent. Hessians and third derivatives are finite differences of the gradient. |
| What the harness checks | Finite outputs of the right shape, all variances $> 0$, every $q_{05} < q_{95}$, held-out score $\ge -100$, at most 5000 target calls per target, wall time $\le 10$ s. |
| Measured | Total error 0.077 on `eight_schools` and 0.063 on `hier_logistic`, against moments and quantiles of cached reference draws. Wall time 1.94 s. The log holds no per-component breakdown. |

## Good to know

- Each split has one target: `eight_schools` (non-centered, $d = 10$) and `hier_logistic` ($d = 18$). The code does not record which two coordinates it chose as hyperparameters.
- The last change (two-pass grid and third-order shift) cut the held-in error from 0.113 to 0.077. The held-out error moved from 0.0633 to 0.0626. The constants (inflation 1.6 and 1.4, the clip ranges, the 5x variance cap) were set by runs on the held-in target.
- The errors are not standardized by the posterior scale, so parameters with large posterior spread dominate the score.
- The `T4` gate (held-out $\ge -100$) passes for any finite output of the right shape. It does not test accuracy.
- The method needs $\nabla \log p$. It is local, finds one mode and gives no $\log Z$ estimate. The `seed` argument is unused, so the output is deterministic.

## Files

- `general_inla.py`: the nested Laplace fit. This is the file the research loop edits.
- `harness.py`: runs the fit under a metered budget and scores it against reference moments. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
