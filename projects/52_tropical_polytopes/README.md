# 52 · Tropical piecewise-linear approximators

An importance-sampling proposal for targets whose log-density is piecewise linear (max-plus) with cusps, skewed tails and two modes. The code fits a Gaussian mixture to them.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.705 held-in / 0.453 held-out, baseline $-0.064$ / 0.081 |
| Score | $\overline{\text{ESS}/M} - 0.2\,\overline{\text{SWD}} - 0.1\,\overline{\min(\hat k, 2)}$ over the targets of a split, higher is better |

## The idea

A tropical (max-plus) log-density $\log p(x) = -\max_j (a_j^\top x + b_j) + \dots$ has polyhedral level sets, kinks on chamber boundaries and linear (Laplace-like) decay. The test targets add a small quadratic term, so their far tails are Gaussian. A Laplace approximation at the mode sees one chamber and one curvature, so it misses skew and separate cones. The program brief proposes proposals built from the polyhedral structure: asymmetric Laplace pieces, tropical polytope mixtures or Student-t mixtures.

None of that structure is in the code. `fit_tropical_approx` in `tropical_approx.py` fits an ordinary mixture of two full-covariance Gaussians plus a broad defensive component. Despite its name, `make_split_gaussian_proposal` builds a plain Gaussian mixture. The harness uses $q$ as an importance proposal: it computes $w = p/q$ on 2048 draws, reports ESS and Pareto $\hat k$, and resamples 1024 draws for the SWD.

## Tricks

- One batched pilot gives the fit its data. The code draws 2048 points from $\mathcal{N}(0, 1.8^2 I)$, evaluates $\log p$ in one call, and self-normalizes the importance weights. Weighted EM with k-means++ seeding then fits the two components with no further target evaluations.
- Two components can sit on two modes or on two sides of a skewed or kinked density. That alone lifted the held-in score from $-0.06$ to 0.68.
- A defensive component with weight 0.05 sits at the weighted pilot mean with variance at least $1.8^2$ per coordinate. It bounds $p/q$ away from the fitted components and lifted the held-out score from 0.33 to 0.45.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with this $q$ is consistent as $M \to \infty$, because the Gaussian components cover all of $\mathbb{R}^d$. |
| Where it can break | $p/q$ stays bounded only if the widest component of $q$ has a wider Gaussian tail than $p$. The code does not check this. On `maxplus_laplace_4d` the target's quadratic term is weak enough that a defensive variance of $1.8^2$ may not cover it, and then the weight variance is infinite. EM on 2048 pilot points from one fixed Gaussian can also miss mass outside the pilot's reach. |
| What the harness checks | A Monte Carlo estimate of $\int q$ in $[0.65, 1.35]$, no NaNs, unstandardized SWD $\le 2.5$ and mean error $\le 2.5$ against a reference, wall time $\le 10$ s, at most 5000 target evaluations for the fit. |
| Measured | The log holds only the composite scores: 0.705 held-in and 0.453 held-out. ESS, $\hat k$ and SWD are not logged separately. |

## Good to know

- The reference draws come from sampling-importance-resampling with a $\mathcal{N}(0, 1.8^2 I)$ proposal and 16,384 points: the same family and scale as the pilot. The reference is itself approximate, and it shares the pilot's blind spots.
- The fit needs only batched $\log p$ values. It uses no gradients.
- The normalization gate tolerates a 35% error, so it would not catch a modest normalization bug. Here $q$ is a proper mixture, so $\int q = 1$ holds exactly.
- The density is global and the two components can land on two modes. The method gives a $\log Z$ estimate through the importance weights, though the harness does not record one.

## Files

- `tropical_approx.py`: the pilot, the weighted EM and the mixture proposal. This is the file the research loop edits.
- `harness.py`: the four targets, the reference sampler, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
