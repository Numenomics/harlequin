# 08 · Active posterior quadrature with control variates

Posterior means, variances, 95% quantiles and $\log Z$ from at most 1,000 target evaluations using two-stage active adaptive importance quadrature (AMIS-QMC), defensive Student-$t$ mixtures, balance-heuristic multiple importance sampling, and Stein control variates.

| | |
| :--- | :--- |
| Output | Expectations without samples (`functional`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -4.85 held-in / -3.37 held-out, baseline -14.75 / -7.73 |
| Score | Minus the summed RMSE of mean, variance and q95 plus $0.1 \times \lvert \log \hat Z \rvert$ error, higher is better |

## The idea

Under a 1,000-evaluation budget, plain Monte Carlo is noisy and a fixed single-stage proposal misses curved ridges or heavy tails. `quadrature.py` splits the budget across discovery, mode finding, and two sequential quadrature stages using only the public `MeteredTarget` methods (`log_prob` and `value_and_grad`).

First, `_discovery` evaluates 64 scrambled Sobol probes in $[-8, 8]^d$ (128 when $d > 12$), `_find_modes` runs multi-start L-BFGS-B keeping the best visited point per start, and `_numerical_hessian` estimates local curvature at each distinct mode. Stage 1 builds a defensive multivariate Student-$t$ mixture $q_1$ (70% tight $\nu = 30$ at scale 1.05 and 30% heavy-tailed $\nu = 4$ at scale 1.40 per mode) and evaluates $n_1 = 256$ warped Sobol points. Stage 2 scores Stage-1 nodes by the active log-weight discrepancy $\log p(x) - \log q_1(x)$, adds a moment-matched Student-$t$ component plus up to 2 local components centered on the highest-discrepancy distinct nodes to form $q_2$, and evaluates the remaining budget from $q_2$. All Stage-1 and Stage-2 nodes are combined under the exact balance-heuristic mixture density $q_{\mathrm{mix}} = \frac{n_1}{n} q_1 + \frac{n_2}{n} q_2$, with Stein zero-variance control variates applied to the mean and second moment.

## Tricks

- `_DefensiveTMixture.sample_qmc` draws power-of-2 scrambled Sobol points in $d + 2$ dimensions (1 coordinate for stratified component assignment, 1 for the $\chi^2_\nu$ radial scale, and $d$ for standard normals), preserving low-discrepancy structure without SciPy balance warnings.
- `_covariance_from_hessian` floors precision eigenvalues at $\max(0.05, 10^{-4}\lambda_{\max})$ and caps covariance eigenvalues at 25.0, while `det_term_capped` bounds each mode's log-determinant contribution relative to the top mode. This stops non-concave ridge points from dominating the Laplace mixture.
- Stein control variates (`_stein_design` and `_stein_estimate`) reuse the scores already returned by `value_and_grad_batch`. The basis functions $\partial_i \log p(x)$ and $1 + x_i\,\partial_i \log p(x)$ have exact mean zero under $p$, and the weighted ridge regression is accepted only when ESS $\ge \max(24, 1.5(2d + 1))$ and weighted residual variance drops by at least 2%.
- Neither $\log \hat Z$ nor raw importance weights are clipped or capped. Adding an arbitrary constant $+17.3$ to `log_prob` shifts the returned `log_Z` by $+17.3$ cleanly.

## Guarantees

| | |
| :--- | :--- |
| In theory | Balance-heuristic multiple importance sampling with a heavy-tailed defensive mixture covering $p$ is consistent, and zero-mean Stein control variates leave the limit unchanged. |
| Where it can break | Any isolated mode missed by the Sobol probes and L-BFGS-B starts receives little mass and is underweighted without a failure certificate. Because $q_2$ is adapted from Stage-1 nodes and combined with Stage 1 via balance-heuristic MIS, finite-sample adaptive bias can remain when budget is small. |
| What the harness checks | At most 1,000 metered evaluations (`log_prob` and `value_and_grad` combined). Finite `mean`, `var`, `q95`, and `log_Z`, each with $\lvert x \rvert \le 10^6$. Wall time $\le 20$ s. No accuracy gate. |
| Measured | Loss 4.85 held-in and 3.37 held-out in 1.94 s, against 14.75 and 7.73 for the 512-point Sobol importance-sampling baseline. |

## Good to know

- An earlier row in `results.tsv` that accessed private `target._metered_lp`, clipped $\log \hat Z$ to $[-5, 5]$, and capped raw importance weights is marked `discard`.
- All target evaluations go through public `MeteredTarget.log_prob` and `MeteredTarget.value_and_grad` (including batched `jax.vmap` calls).
- The method requires gradients of $\log p$ and returns $\log Z$.
- RMSE terms are computed in raw coordinates, so high-variance coordinates (such as `rosenbrock_10d` odd dimensions) contribute most to the loss.

## Files

- `quadrature.py`: discovery, mode finding, two-stage defensive Student-$t$ AMIS-QMC, and Stein control variates. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
