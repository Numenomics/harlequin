# 101 · Continuous WISH

Evidence and posterior draws on $[0, 1]^d$ from random Fourier-parity constraints that halve the volume, constrained optimization in each cell, and a Laplace-mixture importance sampler on the modes it finds.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.0053 held-in / -0.0068 held-out, baseline -0.42 / -0.25 |
| Score | Minus the sum of mean $\lvert \widehat{\log Z} - \log Z \rvert$ and mean SWD to exact draws, higher is better (0 is perfect) |

## The idea

WISH (Weighted-Integrals-And-Sums-By-Hashing) estimates a partition function from the maxima of the integrand under random parity constraints, each of which cuts the space in half. The maxima $M_k$ at depth $k$ approximate the likelihood quantile at volume $2^{-k}$, and a layer-cake sum over $k$ gives $Z$ up to a constant factor. This project uses a continuous version on the unit cube. Each constraint is $\cos(w_j^\top u + \varphi_j) \ge 0$ with a random direction, a high frequency and a uniform phase, so it covers half the cube.

`solve_evidence_and_posterior` in `continuous_wish.py` builds 10 nested cells and solves a constrained MAP problem in each with batched Adam. It computes the layer-cake WISH estimate of $\log Z$ from the median maxima. It then refines all solutions without constraints, deduplicates them into modes, builds a Laplace mixture from Hessians at the modes and runs importance sampling with 20,000 draws from that mixture. The IS estimate is the returned $\log Z$. The WISH estimate is used only when the IS estimate is not finite.

## Tricks

- The hash cells spread the multi-start optimizer. Each deeper cell removes a random half of the remaining volume, often including the best mode so far, so the constrained maxima land on different modes. The solutions from all depths seed the mixture.
- The code measures the cell volumes by Monte Carlo with 120,000 points and raises the frequency by $1.5\times$, up to 4 times, until every depth is within 0.04 of $2^{-k}$.
- The parity constraint enters as a smooth barrier, $\mathrm{softplus}(-\tanh(6c)/0.3)$, and the cube enters through a sigmoid reparameterization. Unconstrained Adam can then work inside each cell.
- Deeper levels warm-start from the best solution of the previous level plus rejection-sampled interior points.
- The returned draws are 6,000 i.i.d. draws from the Laplace mixture, restricted to the cube by rejection. They are not resampled from the IS weights.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized IS with a mixture proposal that covers the posterior gives a consistent $\log Z$ as the number of draws grows. The WISH layer-cake estimate is correct within a constant factor with high probability. |
| Where it can break | The returned draws come from the Laplace mixture with no weight correction. They are exact only when each mode is Gaussian, as in all four test targets. On a skewed or non-Gaussian mode they are biased, and nothing reports it. A mode that no hash cell exposes is missing from both the draws and the proposal. |
| What the harness checks | Draws inside $[0, 1]^d$, finite values, $\lvert \widehat{\log Z} - \log Z \rvert \le 2.5$, SWD $\le 1.0$ and mean error $\le 1.0$ against 2,000 exact draws, total wall time $\le 20$ s. |
| Measured | Held-in: $\log Z$ error 0.0001, SWD 0.0052. Held-out: $\log Z$ error 0.0006, SWD 0.0062. Wall time 15.8 s. |

## Good to know

- All four targets are Gaussians or Gaussian mixtures truncated to the cube, with exact $\log Z$. A Laplace mixture at the modes is close to exact for them, which explains the very small errors.
- The SWD and mean-error gates are loose on the unit cube. Draws inside the cube can hardly exceed them.
- The harness counts no target evaluations. `max_evals` only sets the IS sample size to at least 20,000, and the optimizer, the Hessians and the IS draws are not limited by a budget.
- The method needs the log-likelihood as a JAX function, its gradient and its Hessian. The prior is uniform on the cube.
- The best run took 15.8 s against a 20 s wall limit. A version with the same draws in an earlier commit failed the gate at 20.2 s.

## Files

- `continuous_wish.py`: the solver, `solve_evidence_and_posterior`. This is the file the research loop edits.
- `harness.py`: the unit-cube targets with exact $\log Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
