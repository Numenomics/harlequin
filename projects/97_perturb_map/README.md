# 97 · Learned perturb-and-MAP

Importance sampling (IS) from a proposal built by optimizing randomly perturbed objectives. The code is still the baseline: an isotropic Gaussian around the MAP, with no perturbation and no optimization per draw.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 0.052 held-in / -0.018 held-out |
| Score | Mean IS ESS fraction minus 0.2 × mean SWD, higher is better |

## The idea

Perturb-and-MAP draws a random linear tilt $\eta$ and returns $x^*(\eta) = \arg\max_x [\log p(x) + \eta^\top x]$. The map $\eta \mapsto x^*$ is a transport from the noise distribution. Implicit differentiation of the optimality condition gives its Jacobian, $\partial x^* / \partial \eta = (-H(x^*))^{-1}$, so $\log q(x^*) = \log p_\eta(\eta) + \log \lvert \det(-H(x^*)) \rvert$ is exact. IS with that $\log q$ then removes the bias. The brief also asks for full-covariance or Hessian-matched perturbation noise. None of that is built yet.

The baseline finds the MAP with at most 60 L-BFGS-B iterations and takes central differences of the gradient for the diagonal Hessian. It sets one scale $\sigma = 1/\sqrt{\bar h}$ from the mean curvature, clipped to $[0.3, 2.0]$, and draws 1500 points from $N(\mu, \sigma^2 I)$ with the exact Gaussian $\log q$.

## Tricks

- Curvatures are floored at 0.25 before averaging, so a flat direction cannot make $\sigma$ blow up.
- Nothing further is built. One isotropic scale cannot match the funnel's neck and mouth or the different scales of the hierarchical targets.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q$ is normalized with full support, so self-normalized IS is consistent as the number of draws grows, and the plain IS mean of $w$ is an unbiased estimate of $Z$. A perturb-and-MAP proposal keeps this only where $x^*(\eta)$ is a bijection with an exact Jacobian. |
| Where it can break | On the funnel, a Gaussian proposal has lighter tails in the $x_i$ directions than the target when $v$ is large. The weights can then have infinite variance. ESS and the $\log Z$ estimate become noisy with no warning in the output. |
| What the harness checks | No NaNs and the right shapes. On IS-resampled draws, SWD $\le 3.0$ and mean error $\le 2.0$ per $\sqrt d$. $\lvert \log \hat Z - \log Z \rvert \le 2.5$. At most 80,000 evaluations per target, wall $\le 10$ s. |
| Measured | Held-in: ESS fraction 0.089, mean SWD 0.188, mean $\log Z$ error 0.080. Held-out: ESS fraction 0.041, SWD 0.295, $\log Z$ error 0.228. Wall 0.64 s. |

## Good to know

- The funnels have $v \sim N(0, 0.7^2)$, a mild funnel. The funnel reference draws are exact and its $\log Z$ is 0.
- The skewed hierarchical targets have a latent $z_0$, group effects with mean $0.5 z_0 + 0.15 z_0^2$ and Gaussian observations. Their reference draws and $\log Z$ come from IS with 30,000 prior draws, so the reference has its own error.
- The $\log Z$ gate allows an error of 2.5 nats. That is a factor of about 12 in $Z$.
- Each `value_and_grad` call counts as one evaluation plus one gradient, so it costs 2 against the budget.
- The planned method needs a Hessian at every draw and one optimization per draw. The baseline needs only gradients near the MAP.

## Files

- `perturb_map.py`: the proposal. This is the file the research loop edits.
- `harness.py`: the targets, the reference, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
