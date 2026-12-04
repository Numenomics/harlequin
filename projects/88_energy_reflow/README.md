# 88 · Energy-weighted 1-step reflow

A one-step pushforward map from $N(0, I)$ to the posterior with an exact $\log q$. The code is still the baseline: a diagonal Laplace approximation written as an affine map.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.242 held-in / -0.051 held-out |
| Score | Mean importance-sampling ESS fraction minus 0.2 × mean SWD of the raw draws, higher is better |

## The idea

The brief asks for a single-step map $x_1 = T(x_0)$ with a tractable $\log \lvert \det \nabla T \rvert$. Candidates are a rectified flow reflowed toward the target energy, a triangular or coupling-layer map, or a score-distilled one-step flow. Importance sampling (IS) with the exact $\log q$ would then correct the remaining bias. None of that is built yet.

The baseline finds the MAP with at most 25 L-BFGS-B iterations from the origin. It takes forward differences of the gradient to get the diagonal of the Hessian and maps $x_1 = \mu + s \odot x_0$ with $s_i = 1/\sqrt{h_i}$. Then $\log q(x_1) = \log N(x_0; 0, I) - \sum_i \log s_i$.

## Tricks

- Curvatures are floored at 0.1 and the scales clipped to $[0.2, 3.0]$. This keeps the map finite at a saddle or a flat direction.
- Nothing further is built. The map is a diagonal Gaussian and ignores the correlations, the funnel geometry and the heavy tails of the targets.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is normalized with full support, so self-normalized IS with $\log w = \log p - \log q$ is consistent as the number of draws grows. The map alone has a fixed bias. |
| Where it can break | A Gaussian $q$ on the Student-t target gives weights with infinite variance. A diagonal $q$ on a rotated Gaussian misses the correlations, and the weight ESS falls. The draws themselves stay biased whatever the weights say. |
| What the harness checks | No NaNs. SWD of the raw, unweighted draws $\le 6.0$ and mean error $\le 6.0$ per $\sqrt d$ against 2000 exact reference draws. At most 50,000 evaluations per target, wall $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.041, mean $\hat k$ 0.58, mean SWD 1.42. Held-out: ESS fraction 0.084, mean $\hat k$ 0.93, mean SWD 0.68. Wall 0.46 s. |

## Good to know

- SWD is computed on the draws before any reweighting. The score rewards a map that is close by itself, and IS enters only through the ESS term.
- The harness cannot check that the map has one step or that $\log q$ is right. It only checks finiteness and the loose SWD and mean gates.
- Targets: correlated Gaussians in 8 and 12 dimensions, a 6-dimensional Neal's funnel and an 8-dimensional Student-t with 5 degrees of freedom. The reference draws are exact.
- Pareto $\hat k$ is logged but not used in the score or the gates. A held-out mean of 0.93 means the IS weights there are not reliable.
- The method needs gradients of $\log p$.

## Files

- `energy_reflow.py`: the one-step map. This is the file the research loop edits.
- `harness.py`: the targets, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
