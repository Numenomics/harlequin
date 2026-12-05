# 99 · Adaptive α-divergence manifold flows

A mass-covering variational fit within a strict 2,000-evaluation budget that trains a full-covariance Gaussian mixture on the statistical manifold via adaptive $\alpha(t)$-divergence natural-gradient updates and a Multiple Importance Sampling replay buffer.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Implemented. Score 0.902 held-in / 0.703 held-out (baseline 0.576 / 0.286) |
| Score | Importance-sampling ESS per sample minus $0.5\times$ a mode-weight TVD or SWD error, higher is better |

## The idea

Reverse-KL variational inference ($\alpha = -1$) is mode-seeking and collapses onto a single mode of multimodal targets or a narrow chord of curved targets. Mass-covering $\alpha$-divergences ($\alpha > 0$) weight target regions by $(p/q)^\alpha$: $\alpha = 1$ gives forward KL $\mathrm{KL}(p \Vert q)$, $\alpha = 0.5$ gives Hellinger-weighted stabilization, and $\alpha > 1$ moves toward the $\chi^2$ divergence whose minimization maximizes IS ESS.

`fit_and_sample_alpha_flow` in `alpha_manifold_flow.py` uses only `target.log_prob_batch` (1 call per point instead of 2 for gradients), spending all 2,000 evaluations across 5 adaptive rounds of 400 draws. Every round appends its draws and exact proposal density to a Multiple Importance Sampling (MIS) replay buffer using the balance heuristic (`_eval_mis_log_q_buf`). `_alpha_natural_gradient_fit` updates a $K$-component full-covariance Gaussian mixture (`_GaussianMixtureManifold`) by mirror-descent natural-gradient steps in expectation parameters with $\alpha$-divergence importance weights $u_i^{(\alpha)} \propto p(x_i)^\alpha q(x_i)^{1-\alpha} / q_{\mathrm{buf}}(x_i)$, annealing $\alpha(t)$ from $0.6 \to 1.0$ in early rounds (mass-covering) to $1.0 \to 1.2$ in later rounds (ESS-sharpening).

## Tricks

- Round 0 draws 400 points from a broad isotropic Student-t distribution ($\sigma = 1.6, \nu = 5$) so separated modes and curved ridges receive initial coverage without gradient calls.
- Each subsequent round samples 400 points from a slightly broadened copy of the current mixture (covariance scaled by 1.20 in rounds 1 to 2 and 1.08 in rounds 3 to 4) and records the exact proposal object in the MIS buffer.
- Component covariance updates apply empirical Bayes shrinkage toward the diagonal based on each component's effective sample size, preventing singular or overfit 6D covariances from small clusters.
- After all 2,000 target calls are collected, an 80/20 split of the MIS buffer evaluates candidate mixtures with $K \in \{2, 3, 5, 8\}$ (two restarts each plus the adapted mixture) by a validation IS ESS proxy, then polishes the winner on the full 2,000-point buffer at zero extra target cost.

## Guarantees

| | |
| :--- | :--- |
| In theory | `_GaussianMixtureManifold` has an exact, normalized closed-form `logpdf`, so self-normalized IS is consistent as the sample size grows and plain IS is unbiased for $Z$ whenever $q$ covers the support of $p$. |
| Where it can break | On high-dimensional targets where the initial broad Student-t probe misses a narrow distant mode, the MIS buffer never sees that mode and the mixture cannot recover it. Increasing $\alpha > 1$ too aggressively on a small buffer can inflate weight variance. |
| What the harness checks | At most 2,000 target calls during the fit (a gradient call counts twice). 1,000 draws with finite values and finite $\log q$. The IS estimate of $\log Z$ within 3 nats of the truth on every target. Total wall time $\le 10$ s. |
| Measured | Held-in: score 0.902, ESS 0.925 per draw, mean error 0.048. Held-out: score 0.703, ESS 0.744 per draw, mean error 0.082. Wall time 0.83 s. |

## Good to know

- The fit is zeroth-order: it calls only `target.log_prob_batch` (2,000 calls per target, 0 gradient calls) and never calls `raw_log_prob_batch` or reads target attributes.
- The error term mixes two units: mode-weight TVD on `bimodal_gmm_4d` and `trimodal_gmm_6d`, and sliced Wasserstein distance to 2,000 exact draws on `skew_banana_4d` and `skew_student_6d`.
- The final 1,000 IS evaluations in `harness.py` do not count against the 2,000-call fit budget.
- `skew_student_6d` is a Gaussian with a quadratic mean shift rather than a heavy-tailed Student-t. All four targets have $\log Z = 0$.

## Files

- `alpha_manifold_flow.py`: the adaptive $\alpha(t)$-divergence natural-gradient mixture flow (`fit_and_sample_alpha_flow`).
- `harness.py`: the four targets, the budget, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
