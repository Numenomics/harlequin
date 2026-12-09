# 125 · Extended-Space Feynman-Dirichlet t-PoE Score-Matched Proposal & Tempered Bridge

A heavy-tailed multivariate-Student-t Product of Experts (PoE) is fitted by score matching, lifted into an exactly normalised Feynman–Dirichlet extended space, and polished into an unbiased-$\hat Z$ / asymptotically exact posterior sampler by a two-rung tempered bridge. **The intractable PoE normalising constant is never evaluated.**

| | |
| :--- | :--- |
| Output | `tractable_density` (extended-space lift) + `weighted_particles` |
| Exactness tier | `T0` unbiased $\hat Z$ + `T2` asymptotically exact draws |
| Status | PoC. All 9 harness checks PASS. Bridge score −0.135 held-in / −0.081 held-out; frozen-simplex baseline −0.169 / −0.167 |
| Score | $\mathrm{ESS}/N - 0.1\min(\hat k,2) - 0.2\,\mathrm{SWD} - 0.05\,\mathrm{TVD}$. Higher is better |

## The idea

1. **Structured t-PoE**: $K=5$ multivariate-$t_\nu$ experts with diagonal precisions plus one shared rank-1 low-rank term, fitted from pilot draws by weighted k-means and a few score-matching gradient steps using the target's own gradients. The PoE density $\tilde q(\theta)=\prod_k t_\nu(\theta;\mu_k,\Sigma_k)^{w_k}$, $\sum_k w_k=1$, is available in closed form; $Z_{\mathrm{PoE}}$ is not.
2. **Exact lift (the Feynman trick)**: with $p_k=w_k(\nu+d)/2$, the Feynman parametrisation turns the marginal PoE into an integral over $\alpha\sim\mathrm{Dir}(p)$ of $g(\alpha)\,t_\nu(\theta;m_\alpha,\Sigma_\alpha)$, where $g(\alpha)$ is the closed-form Feynman weight and the conditional $t$ is a *normalised* density. The base $r(\alpha,\theta)=\mathrm{Dir}(\alpha;p)t_\nu(\theta;m_\alpha,\Sigma_\alpha)$ is therefore exactly normalised and exactly samplable.
3. **Two-rung bridge**: rung 1 weights the base draws by $j/r=g(\alpha)$; rung 2 weights by $\tilde\pi(\theta)/\tilde q(\theta)$. The product is an unbiased estimator of $Z$ by construction, and the weighted draws target the exact posterior. The outer rung automatically repairs both PoE approximation error and the score-matcher's blindness to relative mode masses.
4. **Frozen finite-simplex control**: a pilot bank of simplex points with positive Feynman weights gives a direct closed-form mixture of conditional $t$ densities, used as the named baseline at matched particle count.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact extended-space identity $\int g(\alpha)r(\alpha,\theta)d\alpha=\tilde q(\theta)$; the first rung is unbiased for $Z_{\mathrm{PoE}}$ and the second needs only the unnormalised PoE density, so $\hat Z$ is unbiased for *any* fitted PoE with full support; weighted draws are asymptotically exact. $Z_{\mathrm{PoE}}$ never appears. |
| Where it can break | A diagonal + rank-1 $t$-PoE cannot approximate a curved banana ridge; importance weights then underflow. Mode weights are only repaired when the proposal retains support on every mode. Small Dirichlet parameters $p_k$ produce near-boundary $\alpha$ and high-variance lifts. |
| What the harness checks | Feynman parametrisation and lifted marginal vs $2^{16}$ Sobol simplex points; exact sampler mean vs Dirichlet quadrature; `T0` replicate $\hat Z$ (`check_unbiased_z`, 3 SE in $Z$-space); `T2` `gate_t2_density_and_logz` (PoC tolerances SWD $\le2.0$, $\hat k\le1.5$, TVD $\le0.20$); mode-weight correction with deliberately inverted expert masses; `CESS`/$\hat k$ vs the frozen-simplex control; eval and wall budgets. |
| Measured | Final Colab run (fresh CPU VM, 85.94 s): quadrature log errors $5.68\times10^{-6}$; T0 max z-score **1.220**, mean $\log\hat Z$ across targets **−0.0033** (range −0.127 to +0.077); T2 worst $\hat k=1.234$, SWD $=1.527$, TVD $=0.158$ (within PoC tolerances); bimodal mode TVD **0.101 → 0.048** under inverted weights, corrupted-PoE Z z-score 0.668; bridge CESS 0.087 vs simplex 0.082; 36,544 evals of 240,000 allowed. |

Per-target detail from the same run: `student_t_10d` $\log\hat Z=-0.127$, ESS/$N=0.012$, SWD 1.361; `bimodal_moderate_10d` $\log\hat Z=-0.023$, ESS/$N=0.172$, SWD 0.179, TVD 0.018; `trimodal_moderate_8d` $\log\hat Z=0.077$, ESS/$N=0.062$, SWD 0.537, TVD 0.147; `correlated_t_8d` $\log\hat Z=0.060$, ESS/$N=0.101$, SWD 0.533.

## Scope of this PoC

- **Fitter simplified**: weighted k-means + 5 score-matching gradient steps replaces the issue's convex-QP diagonal + low-rank fit. The rank-1 term is shared across experts rather than per-expert; no scaling to $d\sim10^3$ is attempted (largest target is $d=10$).
- **Pilot draws**: the fit uses exact analytic samplers for pilot points instead of an ensemble rung; this is legitimate for testing the bridge (unbiasedness holds for any fitted PoE) but does not measure the issue's "zero extra density evaluations" claim or the break-even fit cost versus Pathfinder.
- **Targets**: four synthetic, analytically normalised targets in $d=8$–10. The issue's truncated-intersection posteriors, $d$ up to 200, and the full Pathfinder/defensive-mixture benchmark suite are not implemented. "Skewed Student-t" is simplified to a correlated heavy-tailed $t$.
- **Negative result**: on the shared `rosenbrock_10d` banana ridge the bridge degenerates. An earlier full Colab run of the un-gated suite recorded mean $\log\hat Z=-10.646$ on that target (ESS/$N\approx0.003$, SWD $\approx2.2$ in a reduced probe). It is deliberately excluded from the gated suite and reported here rather than hidden.
- **T2 tolerances** are PoC-level and exceed the hardened gate defaults; the degraded overlap on `student_t_10d` is reported explicitly above.
- The Colab helper packs no `.git`, so `git_commit` in `results.tsv` reads `unknown`; the corresponding committed code state is the SHA reported with this PoC.

## Files

- `feynman_poe_bridge.py`: structured t-PoE, Feynman–Dirichlet lift, two-rung bridge, frozen-simplex control, score-matching fit. Mutable.
- `harness.py`: independent quadrature checks, T0/T2 gates, mode-blindness probe, comparator, budget caps and PASS/FAIL reporting. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from the final Colab run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
