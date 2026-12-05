# 41 · Hyperbolic-space geodesic samplers

HMC for hierarchical funnels that learns a coordinate-order-invariant log-scale warp during a two-stage warmup, then samples in the warped chart with the exact Jacobian.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 37.21 held-in / 0.45 held-out, baseline -1.35 / -3.28 |
| Score | Mean min-ESS per 1000 gradient evaluations $- 2 \cdot$ mean standardized SWD, higher is better |

## The idea

In a funnel, the scale of a location coordinate is $\exp$ of a linear function of a scale coordinate, so step sizes that fit the neck fail in the mouth. The brief frames this as hyperbolic geometry. The code does not use a hyperbolic metric or geodesic integrator. It learns a permutation-equivariant non-centering diffeomorphism instead.

`run_chain` splits the 400 warmup iterations into three phases:

1. Stage 1a runs 150 iterations of diagonal-mass HMC in $x$ (16 leapfrog steps) and collects the last 100 draws. `learn_warp` computes the pairwise $R^2$ of each coordinate $x_j$ predicting $\log x_i^2$, ranks coordinates by net outgoing excess $R^2$ into a permutation `perm` that places scale anchors first, and fits a strictly lower-triangular single-anchor coupling $w$ in permuted order.
2. Stage 1b maps into the coarse warped chart $u_1$ (`_u_forward`) and runs 150 iterations of HMC there so the chain explores both neck and mouth. Those draws are mapped back to $x$ (`warp_draws`), and `learn_warp` refits `(w, perm, inv_perm)` on the better-mixed draws before freezing the warp.
3. Stage 2 runs 100 iterations of dual-averaging step-size calibration in the frozen chart $u$ at the sampling trajectory length ($L = 7$). Sampling runs 800 iterations in $u$ on $\log p(x(u)) + \sum_i w_i \cdot x_{\text{ord}, <i}$ (exact since $|\det P| = 1$ for any permutation) and maps draws back to $x$.

## Tricks

- Ranking coordinates by net outgoing excess $R^2$ (`anchor_score`) removes the fixed $j < i$ order assumption. Scale parameters placed after location parameters (as in `horseshoe_regression`) are moved ahead of the coordinates they scale.
- One anchor per coordinate avoids collinear proxy couplings among location coordinates that share the same latent scale.
- Couplings are shrunk linearly from 0 at $R^2 = 0.05$ to full weight at $R^2 = 0.30$, scaled by 0.90, and capped at $\lvert w\rvert \le 0.45$ so the warp never overshoots the exact funnel exponent 0.50.
- Refitting the warp after Stage 1b uses draws from the already-warped chart at zero extra target evaluations, reducing finite-warmup bias in higher dimensions.

## Guarantees

| | |
| :--- | :--- |
| In theory | After warmup, the permutation and lower-triangular warp are fixed diffeomorphisms and HMC uses exact Metropolis-Hastings in $u$. The chain is asymptotically exact for any learned warp. |
| Where it can break | On tightly coupled curved ridges with small likelihood noise (such as `horseshoe_regression`), a single log-scale anchor and short fixed trajectories ($L = 7$) leave residual correlation and lower ESS. The chain stays valid, but short runs can still mix slowly on the hardest scale coordinates. |
| What the harness checks | Standardized SWD $\le 2.5$ and mean error $\le 1.0\sigma$ against cached reference draws, no NaNs, chain shape $(800, d)$, at most 120,000 counted evaluations per target, wall time $\le 30$ s. |
| Measured | Held-in: 38.67 min-ESS per 1000 gradients, standardized SWD 0.727. Held-out: 2.30 min-ESS per 1000 gradients, standardized SWD 0.925. Wall time 21.22 s across 4 chains of 800 draws after 400 warmup iterations. |

## Good to know

- Compared to the earlier fixed-$j < i$ warp (held-out score 0.194, SWD 1.012), the order-invariant two-stage warp raises held-out score to 0.446 and lowers held-out SWD to 0.925 while keeping held-in score at 37.21.
- The score charges all warmup gradients to the ESS rate.
- It needs gradients of $\log p$. It is local and gives no $\log Z$.

## Files

- `hyperbolic_hmc.py`: DAG-permuted warp learning, two-stage warmup, and HMC chain (`run_chain`).
- `harness.py`: the targets, the gates, and the score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
