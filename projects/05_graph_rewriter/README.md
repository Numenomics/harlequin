# 05 · Posterior coordinate rewriter

A fixed coordinate change $\theta = T(z)$ that makes a fixed, untuned HMC sampler mix faster, with the exact Jacobian term added to the log-density.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 18.9 held-in / 9.35 held-out, baseline 9.76 / 4.82 |
| Score | Mean of minimum ESS per wall-clock second, higher is better |

## The idea

HMC with a fixed step size and unit mass mixes badly when the posterior scales do not match the step. A bijection $\theta = T(z)$ changes the geometry the sampler sees. HMC on $\log p(T(z)) + \log\lvert\det J_T(z)\rvert$ targets the pushforward of the posterior, and mapping the draws back through $T$ gives draws from $p$. The title promises a rewriter that reads the model graph. The interface does not allow that: `build_bijection` receives only the dimension, so the same map goes to every target.

`rewriter.py` uses a soft-clipped scaling per coordinate, $\theta_i = c\, z_i / \sqrt{1 + (z_i/k)^2}$ with $c = 2$ and $k = 6$. Near zero it is $\theta = 2z$, which stretches the posterior relative to the step size of 0.05. Far out it saturates at $\lvert \theta_i \rvert \to ck = 12$.

## Tricks

- The map is diagonal, so $\log\lvert\det J\rvert = \sum_i [\log c - 1.5 \log(1 + (z_i/k)^2)]$ in closed form at $O(d)$ cost.
- The forward map $z_i = y_i / \sqrt{1 - (y_i/k)^2}$ with $y_i = \theta_i / c$ is also closed form, so the round-trip check passes to machine precision.
- The docstring records that an exact funnel non-centering was tried and dropped. With no model access it was also applied to `eight_schools` and `hier_logistic`, where coordinate 0 is a location, and acceptance there fell to zero.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a Metropolis step on the transformed density is exact for any smooth bijection with the correct Jacobian term. |
| Where it can break | This map is a bijection from $\mathbb{R}^d$ onto the box $(-12, 12)^d$, not onto $\mathbb{R}^d$. The sampler therefore targets the posterior truncated to that box. In Neal's funnel each $x$ coordinate has about 3.8% of its mass outside $\lvert x \rvert < 12$, so the funnel draws miss their tails. The bias is silent. |
| What the harness checks | At 6 points drawn from $\mathcal{N}(0, 0.8^2 I)$: round trip error $\le 10^{-7}$, and the returned log-determinant matches autodiff `slogdet` to $10^{-6}$. Finite draws with $\lvert x \rvert \le 10^6$. Wall time $\le 20$ s. No accuracy gate. |
| Measured | Minimum ESS per second 18.91 held-in and 9.35 held-out. `results.tsv` holds no accuracy numbers. |

## Good to know

- The score divides by wall time and is noisy. A rerun of the identity map scored 12.22 against 9.76 for the baseline, with the same code. The same $c = 2$, $k = 6$ map scored 12.79 in one run and 18.91 in the next.
- The test points of the change-of-variables check lie well inside the box, so the check cannot see the truncation.
- The fixed sampler is 2 chains of 300 iterations, 5 leapfrog steps of size 0.05, unit mass, started at $\mathcal{N}(0, 0.5^2 I)$ in $z$.
- The method needs only $\log p$ and its gradient through the map. It gives no $\log Z$.

## Files

- `rewriter.py`: the bijection, its inverse and its log-determinant. This is the file the research loop edits.
- `harness.py`: the fixed HMC sampler, the checks and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
