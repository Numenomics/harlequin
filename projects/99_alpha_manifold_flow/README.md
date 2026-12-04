# 99 · Adaptive α-divergence manifold flows

A variational fit under a 2,000-evaluation budget, meant to move from mode-seeking reverse KL to mass-covering $\alpha$-divergences and flows. Only the reverse-KL Gaussian baseline is built so far.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 0.576 held-in / 0.286 held-out |
| Score | Importance-sampling ESS per sample minus $0.5\times$ a mode-weight TVD or SWD error, higher is better |

## The idea

Reverse-KL variational inference picks $q$ to minimize $\mathrm{KL}(q \Vert p)$. That objective is mode-seeking: on a multimodal or skewed target, $q$ sits on one mode and is too narrow, so importance weights $p/q$ have high variance. Rényi or $\alpha$-divergences with $\alpha > 0$, the forward KL and the $\chi^2$ divergence penalize missing mass instead. The plan in `program.md` is to train with such divergences through importance-weighted gradients, and to use a mixture or a coupling flow as $q$.

None of that is in the code yet. `fit_and_sample_alpha_flow` in `alpha_manifold_flow.py` fits a diagonal Gaussian by reverse-KL natural-gradient ascent on the ELBO. The harness then uses $q$ as the proposal for self-normalized importance sampling.

## Tricks

- Natural-gradient preconditioning. The mean step is scaled by $\sigma^2$ and the log-scale step by $1/2$, the inverse Fisher information of a diagonal Gaussian in those coordinates.
- Reparameterization gradients. The ELBO gradient for $\log\sigma$ is $\mathbb E[\nabla \log p \cdot \varepsilon\sigma] + 1$, where the $+1$ comes from the entropy. 30 steps with 32 draws each cost 1,920 calls against the budget of 2,000.
- Gradients are clipped and $\log\sigma$ is held in $[-2.5, 1.5]$, which keeps the fit stable at a fixed learning rate of 0.08.
- Nothing beyond the baseline is built.

## Guarantees

| | |
| :--- | :--- |
| In theory | $\log q$ is exact and normalized, so self-normalized importance sampling with $q$ as proposal is consistent as the number of draws grows, provided $q$ covers the support of $p$. |
| Where it can break | A Gaussian fitted by reverse KL covers one region of a multimodal target. The far modes then get almost no draws, the weights collapse, and the mode weights after resampling are wrong. |
| What the harness checks | At most 2,000 target calls during the fit (a gradient call counts twice). 1,000 draws with finite values and finite $\log q$. The IS estimate of $\log Z$ within 3 nats of the truth on every target. Total wall time $\le 10$ s. |
| Measured | Held-in: ESS 0.626 per draw, mean error 0.099. Held-out: ESS 0.344, mean error 0.115. Wall time 0.28 s. |

## Good to know

- The error term mixes two units. On the mixture targets it is the TVD between true and nearest-centre mode weights after resampling. On the other targets it is the sliced Wasserstein distance to 2,000 exact draws.
- The $\log Z$ gate allows an error of 3 nats. A $q$ that misses a mode with 35% of the mass still passes.
- The final importance weights are computed from target calls that do not count against the fit budget.
- `skew_student_6d` is a Gaussian with a quadratic shift in the mean, so it has light tails despite its name. All four targets have $\log Z = 0$.
- The fit needs gradients of $\log p$. Nothing in it looks for separated modes.

## Files

- `alpha_manifold_flow.py`: the fit and sampler, `fit_and_sample_alpha_flow`. This is the file the research loop edits.
- `harness.py`: the four targets, the budget, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run. It holds only the baseline run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
