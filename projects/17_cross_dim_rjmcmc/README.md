# 17 · Automated cross-dimensional RJMCMC maps

A reversible-jump sampler over nested regression models with $k \in \{1, 2, 3\}$ coefficients, whose birth and death moves are built from per-model Laplace fits so that model switches are almost always accepted.

| | |
| :--- | :--- |
| Output | Correlated draws of $(k, \beta_k)$ (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.533 held-in / 0.651 held-out, baseline 0.126 / 0.044 |
| Score | Model switch rate per step minus $3 \times$ the total variation distance (TVD) of the model probabilities, higher is better |

## The idea

Reversible-jump MCMC (Green 1995) moves between parameter spaces of different dimension with a bijection between $(\theta_k, u)$ and $\theta_{k+1}$, and accepts with the Green ratio, which includes the Jacobian. The hard part is the map. A naive birth that draws the new coefficient from the prior lands far from the posterior of the larger model and is rejected. That was the baseline.

`run_rjmcmc` in `jump_map.py` fits a Laplace approximation $N(m_k, L_k L_k^\top)$ to each model once. A birth from $k$ to $k+1$ whitens the current point, appends a fresh $z \sim N(0, 1)$, and maps the result through the Laplace fit of the bigger model: $\theta' = m_{k+1} + L_{k+1} [L_k^{-1}(\theta - m_k); z]$. A death is the exact inverse. This follows the centering and moment-matching ideas of Brooks, Giudici and Roberts (2003).

## Tricks

- The Jacobian is $\det L_{k+1} / \det L_k$ for any $(m_k, L_k)$. It enters the Green ratio, so the kernel stays exact even if a Laplace fit is poor. A good fit only raises the acceptance rate.
- The Laplace fits use a damped Newton method with central finite differences of the log joint. No gradients are needed. If the linear algebra fails, the fit falls back to the prior.
- Move direction depends on position: from $k = 1$ always propose birth, from $k = 3$ always propose death. At the interior model, the birth probability $q_{\text{up}}$ is set near $p(M_{k+1}) / p(M_k)$, which balances the Green ratio in both directions of an edge.
- $q_{\text{up}}$ is estimated from visit counts in a separate adaptation run. The code takes the larger of the ratios from two half windows, because the switch rate drops faster below the optimum than above it. It then freezes $q_{\text{up}}$ and starts new chains, so the kept draws come from one fixed reversible kernel.
- Within a model, a random walk Metropolis step is preconditioned with $L_k$ and scaled by $2.4 / \sqrt{k}$.

## Guarantees

| | |
| :--- | :--- |
| In theory | The joint chain on $(k, \beta_k)$ satisfies detailed balance with respect to $p(M_k, \beta_k \mid D)$. Model frequencies converge to the posterior model probabilities. |
| Where it can break | The fits assume one Gaussian-like mode per model. With multimodal or strongly non-Gaussian model posteriors, the jumps still give the right answer but are rejected more, and the switch rate falls. The finite-difference Hessian can be poor on badly scaled models. |
| What the harness checks | Model probability TVD $\le 0.08$ against the exact model probabilities, all $k$ in range, no NaN, at most 80 000 log-joint calls per target, wall time $\le 15$ s. |
| Measured | Switch rate 0.542 held-in and 0.656 held-out. Model TVD 0.0030 held-in and 0.0016 held-out. 4 chains of 4800 kept steps per target. |

## Good to know

- All three targets are linear Gaussian regressions. Each model posterior is exactly Gaussian, so the Laplace fit is exact up to finite-difference error and the birth map is close to an exact transport. Switch rates on non-Gaussian models would be lower.
- The harness checks only the model probabilities. It does not compare the coefficient draws $\beta_k$ to the exact conditional posteriors.
- The best possible switch rate is limited by the model probabilities themselves. A chain cannot switch often if one model holds most of the mass.
- It needs only log-joint evaluations, one per proposal.

## Files

- `jump_map.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the nested regression targets, the exact model probabilities, the budget wrapper, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
