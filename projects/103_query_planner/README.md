# 103 · Query-driven lazy inference

An estimator of a single posterior expectation $\mathbb E_p[g(\theta)]$ that inspects the query $g$ first, tilts a heavy-tailed Student-t Laplace proposal toward query-sensitive regions, and applies cross-fitted Stein control variates under a metered evaluation budget.

| | |
| :--- | :--- |
| Output | Weighted functional estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 5.99 held-in / 7.43 held-out, baseline 2.95 / 3.71 |
| Score | Mean of $-\log_{10}(\text{MSE} + 10^{-12})$ over the queries from 10 replicates each, higher is better |

## The idea

A database query planner avoids materializing columns that a query does not touch. In Bayesian inference, a user often wants one functional such as a linear contrast $a^\top\theta$, a tail probability $P(a^\top\theta > c)$, or a quadratic risk $(a^\top\theta)^2$ on a 50D to 100D posterior. Putting the sampling budget along the active direction of $g$ reduces MSE per target evaluation.

`estimate_query` in `query_planner.py` inspects `query_fn` with JAX gradients and random probes at zero target cost. It fits a full-covariance Laplace approximation $(\hat\theta, \hat\Sigma)$ using 14 Adam steps and $d$ batched forward-difference gradient probes (`eps_fd = 1e-5`). For detected tail indicators $1\{a^\top\theta > c\}$, it shifts the proposal center along $\hat\Sigma a$ to the boundary $a^\top\mu_q = c$. It draws 600 samples from a heavy-tailed whitened product Student-t proposal ($\nu = 7$, scaled to match $1.05\,\hat\Sigma$), computes exact self-normalized importance weights $w_i \propto p(\theta_i)/q(\theta_i)$, and subtracts a Stein control variate $\mathcal L_p\phi = \nabla\cdot\phi + \nabla\log p\cdot\phi$ with $\phi = \hat\Sigma\nabla g$ using 2-fold cross-fitting for the control-variate coefficient.

## Tricks

- Query inspection costs zero target evaluations: `_is_affine` compares $\nabla g$ at two random points, and `_detect_tail` evaluates $g$ at 96 random points and fits an L-BFGS-B logistic boundary to recover $(a, c)$.
- The proposal draws independent 1D Student-t($\nu = 7$) coordinates in the whitened Cholesky basis of $1.05\,\hat\Sigma$, scaled by $\sqrt{5/7}$ to match unit variance. Per-coordinate polynomial tails $|z_j|^{-8}$ are heavier than both Gaussian targets and `student60_quad` ($\nu = 8$), giving finite importance-weight variance everywhere.
- 2-fold cross-fitting splits the 600 draws into two halves: `c_for_a` is fitted on half B and applied to half A, and `c_for_b` is fitted on half A and applied to half B. Because each coefficient is independent of the fold it adjusts, the $O(1/n)$ in-sample control-variate bias vanishes.
- On affine queries over Gaussian targets, $g + c\mathcal L_p\phi$ is constant up to floating-point rounding, driving MSE to machine precision ($-\log_{10}(\text{MSE} + 10^{-12}) = 12.0$).

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized IS with a heavy-tailed proposal covering $p$ is asymptotically exact (`T2`) with finite weight variance on all targets with tail index $\nu > 7$. Cross-fitted Stein control variates have exact mean zero under $p$ and eliminate in-sample regression bias. |
| Where it can break | Self-normalized IS retains a small finite-sample ratio bias at small $n$. A unimodal Laplace center misses separated modes on multimodal posteriors. For discontinuous indicator queries $\nabla g = 0$ almost everywhere, so only the boundary-shifted proposal reduces variance. |
| What the harness checks | `MeteredTarget` enforces at most 5,000 target evaluations per replicate (counting every `vmap` element). Across 10 replicates per query, `gate_t0_finite_unbiased` checks $\lvert \bar{\hat g} - g^\ast \rvert \le 3.5$ standard errors. Zero NaNs, total wall time $\le 20$ s. |
| Measured | Mean $-\log_{10}(\text{MSE} + 10^{-12})$ is 5.989 held-in and 7.429 held-out (against baseline 2.953 / 3.714). Wall time 16.91 s. |

## Good to know

- `harness.py` now uses `MeteredTarget` instead of `CountedTarget`. Each replicate uses about $14 + 1 + d + 600 \le 715$ metered evaluations, well below the 5,000 cap.
- Old `results.tsv` rows with in-sample `c_stein` bias and light-tailed Gaussian proposals are marked `discard`.
- The estimator requires reverse-mode gradients of $\log p$ and a JAX-differentiable `query_fn`.

## Files

- `query_planner.py`: query-driven estimator (`estimate_query`).
- `harness.py`: 50D to 100D targets and queries with analytical ground truth, `MeteredTarget` metering, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (superseded biased runs marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
