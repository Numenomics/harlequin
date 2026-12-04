# 103 · Query-driven lazy inference

An estimator of one posterior expectation $\mathbb E_p[g(\theta)]$ that inspects the query $g$ first and spends target evaluations only on what that query needs.

| | |
| :--- | :--- |
| Output | One weighted estimate of a query functional (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 5.86 held-in / 7.65 held-out, baseline 2.95 / 3.71 |
| Score | Mean of $-\log_{10}(\text{MSE})$ over the queries, from 10 replicates each, higher is better |

## The idea

A database query planner does not materialize a whole table when the query touches one column. Here the analogue is that a user rarely needs the full 50- to 100-dimensional posterior, only a contrast $a^\top\theta$, a tail probability $P(a^\top\theta > c)$ or a quadratic risk $(a^\top\theta)^2$. The estimator should put its variance budget where $g$ is sensitive.

`estimate_query` in `query_planner.py` fits a full-covariance Laplace approximation $\mathcal N(\hat\theta, \hat\Sigma)$ and draws 550 samples from $\mathcal N(\mu_q, 1.05\,\hat\Sigma)$. Self-normalized importance sampling corrects the proposal back to $p$. A Stein control variate $\mathcal L_p\phi = \nabla\cdot\phi + \nabla\log p\cdot\phi$ with $\phi = \hat\Sigma\nabla g$ has mean zero under $p$. Its coefficient is fitted on the weighted draws and subtracted.

## Tricks

- The query costs nothing against the budget. The code calls $g$, $\nabla g$ and $\nabla^2 g$ freely: it tests for an affine $g$ by comparing $\nabla g$ at two random points, and it detects an indicator query by evaluating $g$ at 96 random points and fitting a logistic regression that estimates $a$ and $c$.
- For a detected tail query the proposal mean moves along $\hat\Sigma a$ until $a^\top\mu_q = c$. This puts the proposal mean on the fitted boundary, and the weights $p/q$ undo the shift. The share of draws that land in the true event depends on how close the fitted boundary is to the true one.
- On a Gaussian target with a linear query, $g + c^\ast\mathcal L_p\phi$ is constant, so the estimator has zero variance. The fitted $c^\ast$ is clipped to $[-10, 10]$.
- The MAP comes from 14 Adam steps. The Hessian comes from $d$ forward-difference gradient calls at the MAP, batched with `vmap`.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized IS with a Gaussian proposal that covers $p$ is consistent as the number of draws grows. A Stein control variate has mean zero under $p$, so subtracting it adds no bias in the limit. |
| Where it can break | Self-normalization and a coefficient fitted on the same draws both add $O(1/n)$ bias, so the estimate is not exactly unbiased at finite $n$. A Laplace proposal with lighter tails than $p$ gives heavy-tailed weights. On a multimodal target the proposal covers one mode. |
| What the harness checks | Over 10 replicates per query, $\lvert \bar{\hat g} - g^\ast \rvert \le 3.5$ standard errors (`gate_t0_finite_unbiased`). Finite estimates, at most 5,000 target calls per replicate, total wall time $\le 20$ s. |
| Measured | Mean $-\log_{10}$ MSE 5.86 held-in and 7.65 held-out. The log holds no per-query errors. Wall time 17.8 s. |

## Good to know

- The test posteriors are a diagonal Gaussian, a product of independent Student-t marginals ($\nu = 8$) and a Gaussian hierarchical model. A Laplace fit is exact or close for all of them. This explains the very small MSEs.
- The unbiasedness gate compares the bias with the spread across replicates. When the variance is near zero, a small bias would fail it, and the code passes.
- For indicator queries $\nabla g = 0$ almost everywhere, so the Stein control variate vanishes and only the shifted proposal helps. The method needs gradients of $\log p$ and a query written as a JAX function.
- `CountedTarget` records one call per vectorized batch. The 550 proposal draws and the $d$ Hessian probes each count as one call, so the 5,000-call cap does not limit the method, and the score does not measure cost per evaluation.
- Wall time is close to the 20 s limit. A run of the same code with identical scores failed the gate at 20.6 s.

## Files

- `query_planner.py`: the estimator, `estimate_query`. This is the file the research loop edits.
- `harness.py`: the targets, the queries with exact answers, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
