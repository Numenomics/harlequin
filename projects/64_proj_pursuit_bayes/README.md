# 64 · Projection-pursuit conjugate Bayes

A normalized density $q$ built from an orthogonal rotation followed by a lower-triangular quadratic ridge map. One pursued unit direction has a Gaussian marginal, and every orthogonal coordinate is Gaussian given that projection with a quadratic conditional mean.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact (after importance sampling) |
| Status | PoC. Score 0.990 held-in / 0.987 held-out, baseline 0.184 / 0.272 |
| Score | IS-ESS / M minus 0.1 times $\min(\hat k, 2)$ minus 0.2 times SWD, averaged over targets. Higher is better |

## The idea

Projection pursuit finds a one-dimensional direction where a posterior departs most from a Gaussian and models curvature along that direction. Here the proposal rotates latent coordinates $z \sim N(0, I)$ through an orthogonal matrix $Q = [u, Q_\perp]$ after a lower-triangular ridge map:
$y_0 = b_0 + s_0 z_0$, $y_i = b_i + A_i z_0 + C_i z_0^2 + s_i z_i$, $x = Q y$.
Because $Q$ is orthogonal ($\lvert \det Q \rvert = 1$) and the ridge map is lower-triangular with positive slopes $s_i$, $\log q$ is exact with $\log \lvert \det(dx/dz) \rvert = \sum_i \log s_i$. `harness.py` turns $q$ into a `T2` estimator by self-normalized importance sampling with $w = p/q$.

`fit_proj_pursuit` in `proj_pursuit_bayes.py` fits $Q$ and all ridge parameters from gradient probes around the MAP, with no stochastic variational optimization. The baseline is a mean-field Gaussian Laplace approximation followed by the same importance sampling step.

## Tricks

- A short L-BFGS-B run (up to 25 iterations) finds the MAP $\mu$. Central finite differences of the gradient ($\epsilon = 0.02$) yield the local Hessian $H$ and the directional second derivatives $d_2(e_j)$ of $\nabla \log p$ at $\mu$ from the same $2d$ calls.
- Three random unit probes add extra columns to the $d_2$ matrix. For any rotated quadratic ridge target, the columns of $d_2$ span the two-dimensional plane of the ridge axis $u$ and its curvature vector, and $d_2(v)$ vanishes along the in-plane direction $v \perp u$. A 12-point grid search and bounded scalar minimization (`minimize_scalar`) over $\theta \in [0, \pi)$ find $v$ and set $u$ orthogonal to it.
- `_orthonormal_basis_from_direction` builds $Q_\perp$ by QR orthogonalization and diagonalizes $Q_\perp^\top H Q_\perp$. This rotates the orthogonal subspace so conditional covariances at the MAP are diagonal with variances $\sigma_i^2$.
- Sweep A evaluates gradients at 13 MAP-centered points along $u$ with orthogonal coordinates fixed at $\mu_y[1:]$. The denoising identity $E[y_i \mid y_0] = \mu_{y,i} + \sigma_i^2 \partial_i \log p_y(y)$ recovers each conditional mean, and `_quadratic_fit` fits $y_i(y_0)$.
- Sweep B places the orthogonal coordinates on their fitted conditional means along the same 13 points. Fitting a line to $-\partial_0 \log p_y$ gives slope $1/s_0^2$ and intercept $-b_0/s_0^2$, so $b_0 = -\text{intercept} / \text{slope}$ and $s_0 = 1/\sqrt{\text{slope}}$.
- The full fit uses around 110 to 150 gradient calls per target, leaving most of the 2,000-evaluation budget for the 1,024 importance-sampling evaluations.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with an exact, normalized $q$ is consistent as the number of draws grows, provided $p/q$ has finite variance. |
| Where it can break | The model captures one quadratic ridge direction with Gaussian conditionals and constant conditional variances. Multimodal targets, targets with two curved ridges, heteroskedastic funnels, or heavy tails can mismatch $q$, leaving Pareto $\hat k$ as the diagnostic. |
| What the harness checks | At most 2,000 evaluations per target (fit plus IS). A Monte Carlo check that $q$ integrates to a value in $[0.65, 1.35]$. No NaNs in draws, $\log p$, or $\log q$. After resampling by IS weights, SWD $\le 2.5$ and mean error $\le 2.5$ against 1,024 exact reference draws. Wall time $\le 10$ s. |
| Measured | Held-in score 0.990361, held-out score 0.986618, gate pass `True`, wall time 0.05 s. |

## Good to know

- All four harness targets (`banana_4d`, `skewed_corr_4d`, `banana_6d`, `skewed_corr_8d`) belong to the single-ridge conditional-Gaussian family, so the high score confirms exact parameter recovery on this family rather than universal accuracy on arbitrary posteriors.
- `fit_proj_pursuit` requires first-order gradients via `target.value_and_grad`. It uses `seed` for the three random curvature probes.
- The fit is local to a single mode found by L-BFGS-B from the origin and does not estimate $\log Z$.
- The normalization check in `harness.py` accepts any integral estimate in $[0.65, 1.35]$, though `proj_pursuit_bayes.py` has an exact analytical normalizer.

## Files

- `proj_pursuit_bayes.py`: the orthogonal projection-pursuit ridge fit.
- `harness.py`: the targets, gates, IS step, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
