# 41 · Hyperbolic-space geodesic samplers

HMC for hierarchical funnels that learns a log-scale warp of the parameter space during warmup, then samples in the warped chart with the exact Jacobian.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 37.8 held-in / 0.19 held-out, baseline -1.35 / -3.28 |
| Score | Mean min-ESS per 1000 gradient evaluations $- 2 \cdot$ mean standardized SWD, higher is better |

## The idea

In a funnel the scale of a location coordinate is $\exp$ of a linear function of a scale coordinate, so step sizes that suit the neck fail in the mouth. The brief frames this as hyperbolic geometry. The code does not use a hyperbolic metric or geodesic integrator. It learns a non-centering transform instead.

`run_chain` first runs 300 iterations of plain HMC in $x$ (16 leapfrog steps, dual-averaging step size, diagonal mass matrix refreshed once). From the last 225 draws it fits, for each coordinate $i$, a coupling $\operatorname{Var}(x_i \mid x_j) \propto \exp(2 w_{ij} x_j)$ to the one earlier coordinate $j < i$ whose value best predicts $\log x_i^2$. The warp is $u_i = x_i \exp(-w_i \cdot x_{<i})$. It is lower triangular, so $\log\lvert\det \partial x / \partial u\rvert = \sum_i w_i \cdot x_{<i}$ is exact and cheap. HMC then runs on $\log p(x(u)) + \log\lvert\det \partial x/\partial u\rvert$ with 7 leapfrog steps, and the draws are mapped back to $x$.

## Tricks

- One anchor per coordinate. All $\log\lvert x_i\rvert$ in a funnel share the same latent scale, so a multiple regression would pick up collinear proxy couplings. One best predecessor avoids that.
- The coupling is shrunk to zero when the regression $R^2$ is below 0.05 and applied in full above 0.30, so coordinates without scale structure are left unwarped.
- The fitted coupling is scaled by 0.9 and capped at $\lvert w\rvert \le 0.45$. The exact funnel coupling is 0.5, and overshooting it creates a new funnel in the other direction.
- The mass matrix in $u$ comes from the warmup draws pushed through the warp, at no extra target cost. The step size is re-tuned for 100 iterations in $u$ at the sampling trajectory length.

## Guarantees

| | |
| :--- | :--- |
| In theory | The warp is a fixed diffeomorphism after warmup and HMC uses an exact MH correction in $u$. The chain is asymptotically exact for any warp. |
| Where it can break | A poor warp leaves the funnel in place. The chain stays valid but mixes slowly, and in a short run the neck can go under-explored, which shows up as bias in the draws. The warp only couples a coordinate to earlier ones, so it depends on the parameter order. |
| What the harness checks | Standardized SWD $\le 2.5$ and mean error $\le 1.0\sigma$ against cached reference draws, no NaNs, chain shape $(800, d)$, at most 120,000 counted evaluations per target, wall time $\le 30$ s. |
| Measured | Held-in: 39.0 min-ESS per 1000 gradients, standardized SWD 0.60. Held-out: 2.2 min-ESS per 1000 gradients, standardized SWD 1.01. 4 chains of 800 draws after 400 warmup iterations. |

## Good to know

- The gain is concentrated on the held-in set (`neals_funnel_10d`, `eight_schools`). On the held-out set (`neals_funnel_20d`, `horseshoe_regression`) the ESS rate is about 18 times lower and the held-out score is near zero.
- In Neal's funnel the scale coordinate $v$ is coordinate 0, so every location coordinate has it as a predecessor. That ordering is what the lower-triangular warp needs.
- Held-in tuning (warp cap, safety factor) moved the held-out score between -2.0 and 0.44 across runs. The kept setting was chosen on held-in only.
- The score charges warmup gradients to the ESS rate. It needs gradients of $\log p$. It is local and gives no $\log Z$.

## Files

- `hyperbolic_hmc.py`: the warp learning and the HMC chain (`run_chain`). This is the file the research loop edits.
- `harness.py`: the targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
