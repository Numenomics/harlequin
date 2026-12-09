# 125 · Extended-Space Feynman-Dirichlet t-PoE Score-Matched Proposal & Tempered Bridge

A heavy-tailed multivariate-Student-t Product of Experts (PoE) is fitted by score matching, lifted into an exactly normalised Feynman–Dirichlet extended space, and polished into an unbiased-$\hat Z$ / asymptotically exact posterior sampler by a two-rung tempered bridge. **The intractable PoE normalising constant is never evaluated.**

| | |
| :--- | :--- |
| Output | `tractable_density` (extended-space lift) + `weighted_particles` |
| Exactness tier | `T0` unbiased $\hat Z$ + `T2` asymptotically exact draws |
| Status | PoC. **Gate fails**: the `T2` check fails at the default $\hat k\le0.7$ (worst $\hat k=0.728$ on `student_t_10d`); all other checks pass. Bridge score −0.138 held-in / −0.040 held-out; the frozen-simplex control scores higher, −0.111 / −0.019 |
| Score | $\mathrm{ESS}/N - 0.1\min(\hat k,2) - 0.2\,\mathrm{SWD} - 0.05\,\mathrm{TVD}$. Higher is better |

## The idea

1. **Structured t-PoE**: $K=5$ multivariate-$t_\nu$ experts with diagonal precisions plus one shared rank-1 precision term, fitted from pilot draws by k-means (diagonal precisions $1/\mathrm{var}$; rank-1 term = leading positive eigenpair of $C^{-1}-\mathrm{diag}(1/\mathrm{diag}\,C)$ for the pooled covariance $C$) and five score-matching gradient steps on the expert locations using the target's own gradients. The PoE density $\tilde q(\theta)=\prod_k t_\nu(\theta;\mu_k,\Sigma_k)^{w_k}$, $\sum_k w_k=1$, is available in closed form; $Z_{\mathrm{PoE}}$ is not.
2. **Exact lift (the Feynman trick)**: with $p_k=w_k(\nu+d)/2$, the Feynman parametrisation turns the marginal PoE into an integral over $\alpha\sim\mathrm{Dir}(p)$ of $g(\alpha)\,t_\nu(\theta;m_\alpha,\Sigma_\alpha)$, where $g(\alpha)$ is the closed-form Feynman weight and the conditional $t$ is a *normalised* density. The base $r(\alpha,\theta)=\mathrm{Dir}(\alpha;p)t_\nu(\theta;m_\alpha,\Sigma_\alpha)$ is therefore exactly normalised and exactly samplable.
3. **Two-rung bridge**: rung 1 weights the base draws by $j/r=g(\alpha)$; rung 2 weights by $\tilde\pi(\theta)/\tilde q(\theta)$. The product is an unbiased estimator of $Z$ by construction, and the weighted draws target the exact posterior. Both weights hit the same base draw with no move or resampling in between, so this is one importance-sampling step on the extended space with target $\tilde\pi(\theta)j(\alpha\mid\theta)$, not a tempered ladder. The outer rung automatically repairs both PoE approximation error and the score-matcher's blindness to relative mode masses.
4. **Frozen finite-simplex control**: a pilot bank of 96 simplex points with positive Feynman weights gives a direct closed-form mixture of conditional $t$ densities. It is the named baseline, run with the same particle count, replicate count, resample size and SWD projections as the bridge.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact extended-space identity $\int g(\alpha)r(\alpha,\theta)d\alpha=\tilde q(\theta)$; the first rung is unbiased for $Z_{\mathrm{PoE}}$ and the second needs only the unnormalised PoE density, so $\hat Z$ is unbiased for *any* fitted PoE with full support; weighted draws are asymptotically exact. $Z_{\mathrm{PoE}}$ never appears. |
| Where it can break | A diagonal + rank-1 $t$-PoE cannot approximate a curved banana ridge; importance weights then underflow. Mode weights are only repaired when the proposal retains support on every mode. Small Dirichlet parameters $p_k$ produce near-boundary $\alpha$ and high-variance lifts. |
| What the harness checks | Feynman parametrisation and lifted marginal vs $2^{16}$ Sobol simplex points, on a demo PoE with a non-zero rank-1 term so the Woodbury path is exercised; exact sampler mean vs Dirichlet quadrature; `T0` replicate $\hat Z$ (`check_unbiased_z`, 3 SE in $Z$-space); `T2` `gate_t2_density_and_logz` at its default tolerances (SWD $\le1.5$, $\hat k\le0.7$, $|\log\hat Z|\le2.5$, TVD $\le0.15$); mode-weight correction with deliberately inverted expert masses; the frozen-simplex comparator (reported, not gated); eval and wall budgets. |
| Measured | Colab CPU run after the review fixes (68.4 s, 56,000 of 240,000 evals): quadrature log errors $1.06\times10^{-5}$; T0 max z-score **1.386**; T2 **FAIL**: worst replicate-0 $\hat k=0.728$ (`student_t_10d`), worst SWD $1.339$, worst TVD $0.065$; bimodal mode TVD **0.116 → 0.065** under inverted weights, corrupted-PoE $Z$ z-score 1.954; comparator ESS/$N$ 0.089 (bridge) vs 0.106 (simplex), mean $\hat k$ 0.58 vs 0.62, SWD 0.589 vs 0.539. |

Per-target detail from the same run (means over 8 replicates of 768 particles): `student_t_10d` $\log\hat Z=-0.106$, ESS/$N=0.013$, $\hat k=0.90$, SWD 1.236; `bimodal_moderate_10d` $\log\hat Z=-0.026$, ESS/$N=0.145$, SWD 0.223, TVD 0.089; `trimodal_moderate_8d` $\log\hat Z=0.053$, ESS/$N=0.065$, SWD 0.405, TVD 0.087; `correlated_t_8d` $\log\hat Z=-0.071$, ESS/$N=0.132$, SWD 0.492.

### What the measurements say

Unbiasedness holds: every target's replicate $\hat Z$ is within 1.4 SE of the truth, and the bridge repairs inverted mode masses (TVD 0.116 → 0.065). The `T2` claim holds only on three of four targets: on `student_t_10d` the importance weights are too heavy-tailed ($\hat k$ 0.73 for the gated replicate, 0.90 averaged) for the draws to be called reliable. The bridge does not beat the simpler frozen finite-simplex mixture: at equal particles, replicates and SWD projections the control has higher ESS/$N$ and lower SWD, and its score is higher on both splits. The earlier PASS rested on a $\hat k\le1.5$ tolerance and on a control whose SWD was measured on its raw, unweighted proposal draws.

## Scope of this PoC

- **Fitter simplified**: k-means + 5 score-matching gradient steps on the locations replaces the issue's convex-QP diagonal + low-rank fit. The rank-1 term is shared across experts rather than per-expert; no scaling to $d\sim10^3$ is attempted (largest target is $d=10$).
- **Pilot draws**: the fit uses exact analytic samplers for pilot points instead of an ensemble rung; this is legitimate for testing the bridge (unbiasedness holds for any fitted PoE) but does not measure the issue's "zero extra density evaluations" claim or the break-even fit cost versus Pathfinder.
- **Targets**: four synthetic, analytically normalised targets in $d=8$–10. The issue's truncated-intersection posteriors, $d$ up to 200, and the full Pathfinder/defensive-mixture benchmark suite are not implemented. "Skewed Student-t" is simplified to a correlated heavy-tailed $t$.
- **Negative result**: on the shared `rosenbrock_10d` banana ridge the bridge degenerates. An earlier full Colab run of the un-gated suite recorded mean $\log\hat Z=-10.646$ on that target (ESS/$N\approx0.003$, SWD $\approx2.2$ in a reduced probe). It is deliberately excluded from the gated suite and reported here rather than hidden.
- **No tempering**: the two rungs are applied as one extended-space importance weight. There are no intermediate tempered distributions or MCMC moves (`TCE`).
- The Colab helper packs no `.git`, so `git_commit` in `results.tsv` reads `unknown`; the corresponding committed code state is the SHA reported with this PoC.

## Files

- `feynman_poe_bridge.py`: structured t-PoE, Feynman–Dirichlet lift, two-rung bridge, frozen-simplex control, score-matching fit. Mutable.
- `harness.py`: independent quadrature checks, T0/T2 gates, mode-blindness probe, comparator, budget caps and PASS/FAIL reporting. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from the final Colab run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
