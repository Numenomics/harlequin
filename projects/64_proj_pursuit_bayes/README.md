# 64 · Projection-pursuit conjugate Bayes

A normalized density $q$ built from a triangular ridge map: one leading axis is Gaussian, and every other coordinate is Gaussian given that axis with a quadratic conditional mean. All parameters are read off from a few dozen gradient probes.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact (after importance sampling) |
| Status | PoC. Score 0.981 held-in / 0.974 held-out, baseline 0.184 / 0.272 |
| Score | IS-ESS / M minus 0.1 times $\min(\hat k, 2)$ minus 0.2 times SWD, averaged over targets. Higher is better |

## The idea

Projection pursuit looks for the one-dimensional directions where a distribution departs most from a Gaussian and models those directions explicitly. Here the departure is a curved conditional mean, as in a banana. The proposal is the map
$y_0 = b_0 + s_0 z_0$, $y_i = b_i + A_i z_0 + C_i z_0^2 + s_i z_i$ with $z \sim N(0, I)$.
It is lower-triangular, so $\log q$ is exact, with $\log \lvert \det \rvert = \sum_i \log s_i$. The harness turns $q$ into a `T2` method by self-normalized importance sampling with $w = p/q$.

`fit_proj_pursuit` in `proj_pursuit_bayes.py` fits this map with no stochastic optimization. The baseline was a mean-field Laplace approximation followed by the same importance sampling.

## Tricks

- A short L-BFGS run (20 iterations) finds the mode. Central differences of the gradient give the Hessian diagonal, and its inverse, clipped to $[0.04, 25]$, gives each conditional variance $\sigma_i^2$.
- The direction search is discrete: it tries each coordinate axis. For axis $j$ it probes the gradient at 9 points along that axis and fits a quadratic to every other gradient component. The axis with the largest summed squared quadratic coefficient becomes the leading axis.
- Conditional means come from a denoising identity. With the other coordinates at 0, $E[y_i \mid y_0] = y_i + \sigma_i^2 \partial_i \log p(y)$. This is exact when $y_i \mid y_0$ is Gaussian with variance $\sigma_i^2$. A quadratic fit over 13 points along the leading axis gives $b_i$, $A_i$ and $C_i$.
- A second sweep places the other coordinates on their fitted conditional means. Then $-\partial_0 \log p$ is linear in $y_0$ for a Gaussian marginal, and a line fit gives $b_0$ and $s_0$.
- The fit uses roughly 100 to 150 gradient calls. That leaves most of the 2,000-evaluation budget for the 1,024 importance-sampling evaluations.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with an exact, normalized $q$ is consistent as the number of draws grows, provided $p/q$ has finite variance. |
| Where it can break | The family has one leading axis, which must be a coordinate axis. All other coordinates are conditionally independent given it, with quadratic means and constant variances. A target outside this family gets a mismatched $q$, and the Pareto $\hat k$ is then the only warning. A target with heavier tails than $q$ gives infinite-variance weights. |
| What the harness checks | At most 2,000 evaluations per target, fit plus IS. A Monte Carlo check that $q$ integrates to a value in $[0.65, 1.35]$. No NaNs in draws, $\log p$ or $\log q$. After resampling by IS weights, SWD $\le 2.5$ and mean error $\le 2.5$ against 1024 exact reference draws. Wall time $\le 10$ s. |
| Measured | The log records only the combined score. A score of 0.98 means IS-ESS / M is close to 1, so $q$ nearly equals $p$ on these targets. Wall time is 0.05 s. |

## Good to know

- Both target families (banana and skewed-correlated) are exactly of the form $x_0 \sim N(0, 1)$, $x_{i} \mid x_0$ Gaussian with a quadratic mean in $x_0$ and constant variance. The model family contains them, so the near-perfect score shows the fit recovers the right member. It says nothing about targets outside the family.
- It needs gradients of $\log p$. It does not use the `seed` argument for the fit, so the fit is deterministic.
- It is local around one mode and gives no estimate of $\log Z$.
- The normalization gate is loose. It accepts any $q$ whose integral estimate lies within 35% of 1.

## Files

- `proj_pursuit_bayes.py`: the ridge-map fit. This is the file the research loop edits.
- `harness.py`: the targets, the gates, the IS step and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
