# 04 · Beating Pathfinder

A fast importance-sampling proposal: a Student-t mixture placed at L-BFGS end points, shaped by finite-difference Hessians and picked by its own Pareto $\hat k$ on pilot draws.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.351 held-in / 0.657 held-out, baseline -1.07 / 0.0018 |
| Score | Fraction of targets with $\hat k < 0.7$, plus $0.3 \times$ mean IS-ESS ratio, minus $0.2 \times$ mean SWD. Higher is better |

## The idea

Pathfinder fits Gaussians along an L-BFGS path and uses the best one as an importance-sampling proposal. A single Gaussian at one mode gives heavy importance weights on funnels and heavy-tailed targets. `warper.py` builds a proposal $q$ with heavier tails and more than one center, and it returns the exact normalized $\log q$. Importance weights $p/q$ then make any expectation consistent as the number of draws grows.

The code runs 4 bounded L-BFGS-B paths (one from the origin, three from $\mathcal{N}(0, 1.5^2 I)$). The end points become component centers. Each center gets a covariance from the inverse of the negative Hessian of $\log p$. The Hessian comes from central differences of the gradient. It uses the path end points only. It does not use the L-BFGS inverse-Hessian approximations along the path, as Pathfinder does.

## Tricks

- Student-t components with closed-form normalization give heavier tails than a Gaussian. A wide Student-t component with at most 4 degrees of freedom at the best point (weight 0.08) and one at the origin (weight 0.05) act as a defensive mixture, so the weights stay bounded where the main components miss mass.
- End points that sit on the $\pm 8$ box are dropped as trapped. Funnels and the horseshoe have no clear mode, so the origin component is always kept.
- Negative-Hessian eigenvalues are clipped to a floor relative to the largest one. Where the target is not concave this still gives a valid covariance.
- The code builds 9 candidate proposals: a diagonal Gaussian, and the mixture for each of 4 tail indices ($\nu = 3, 5, 10, \infty$) and 2 covariance inflations. Each candidate draws 384 pilot points, and the code picks the one with the best pilot score: 1 if $\hat k < 0.7$, plus $0.3 \times$ the ESS ratio, minus $0.05 \hat k$. This mirrors the harness formula without its SWD term.
- A second stage adds 4 components at the pilot points with the largest $\log w$, which is where $q$ underweights $p$. They take 20% of the weight. The code keeps this mixture only if its pilot score is no worse.

## Guarantees

| | |
| :--- | :--- |
| In theory | With exact normalized $\log q$ and $q > 0$ wherever $p > 0$, self-normalized importance sampling is consistent. Heavy-tailed mixture components make $q$ cover the tails. |
| Where it can break | Consistency needs finite weight variance to be useful. With $\hat k$ near 0.7 the convergence is very slow. An unvisited mode far from all L-BFGS end points gets almost no proposal mass. |
| What the harness checks | Returned `log_q` matches `log_q_fn(samples)` to $10^{-6}$. No NaNs. SWD $\le 20$ and scaled mean error $\le 20$. Wall time $\le 10$ s per model and $\le 20$ s in total. At most 50,000 target evaluations per target. |
| Measured | $\hat k < 0.7$ on all 5 targets. IS-ESS ratio 0.033 held-in and 0.281 held-out. SWD 6.80 held-in and 2.14 held-out. The baseline had $\hat k < 0.7$ on 1 of 3 held-in and 1 of 2 held-out targets, ESS ratio 0.018 on both, SWD 7.02 and 2.52. |

## Good to know

- Most of the score gain comes from the step function $\hat k < 0.7$, which went from 0.33 to 1.00 held-in and from 0.50 to 1.00 held-out. On held-in, an IS-ESS of 3.3% is about 17 effective draws out of 512.
- The SWD is measured on the raw draws from $q$, without importance weights, and in raw coordinates. It measures the proposal and not the reweighted estimate.
- The harness checks that `log_q` is self-consistent. It does not check that $q$ integrates to one. Normalization holds because each component has a closed-form normalizer and the weights sum to one.
- The pilot selection optimizes the $\hat k$ and ESS terms of the harness score, using the target's own log-density on pilot draws. These evaluations count against the budget.
- It needs the gradient of $\log p$. Each Hessian costs $2d$ gradients. It gives no $\log Z$ in the output, though the importance weights would give one.

## Files

- `warper.py`: the optimizer runs, the mixture and the pilot selection. This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
