# 113 · Exact Prefix-Integral Marginalization of Ordered Cutpoints Across Empty Ordinal Categories

Exact integrated mass and i.i.d. backward restoration of the whole ordered cutpoint block in an Albert–Chib cumulative ordinal model, even when several consecutive categories are empty and their cutpoints share one feasible gap. A piecewise-polynomial prefix-integral operator on a data-derived breakpoint grid replaces the slow random walk of scalar truncated-Gibbs cutpoint updates.

| | |
| :--- | :--- |
| Output | Exact block integral + conditional CDFs (`functional`) composing into i.i.d. block draws (`mcmc_stream`) |
| Exactness tier | `T0` for the conditional block integral and backward draws; `T2` for the sampler as an exact block-Gibbs sweep given utilities |
| Status | PoC. Score -0.000000 held-in / -0.014588 held-out, baseline -5.000000 / -0.017354 |
| Score | $-\text{rel.err}_{\text{block mass}} - \text{KS}_{\text{sampler}}$ (both lower-is-better errors negated). Higher is better |

## The idea

Given latent utilities $v_i$, cutpoint $c_j$ is confined to $[L_j, U_j]$, where $L_j$ is the largest utility at or below category $j$ and $U_j$ is the smallest utility above $j$. With a bounded-support ordered product prior $p(c)\propto \mathbf{1}_{c_1<\dots<c_m}\prod_j b_j(c_j)\mathbf{1}_{[L_j,U_j]}(c_j)$, define $w_j=b_j\mathbf{1}_{[L_j,U_j]}$ and

$$H_0(t)=1,\qquad H_j(t)=\int_{-\infty}^{t} w_j(s)\,H_{j-1}(s)\,ds .$$

`empty_ordinal_cutpoints.py` evaluates $H_j$ as an exact piecewise polynomial on the union of all window endpoints. Three things follow:

1. **Block mass**: $H_m(+\infty)$ is the exact integrated cutpoint mass — including the case where $r$ consecutive empty categories give $r$ cutpoints one common window $[L, U]$, for which the uniform-prior mass is $(\Delta)^m/m!$ rather than the naive $\prod_j (U_j-L_j)$.
2. **Conditional CDFs**: because $H_j$ is the antiderivative of the backward weight, $P(c_j\le s \mid c_j<c_{j+1})=H_j(s)/H_j(c_{j+1})$, no extra integration.
3. **Exact backward restoration**: draw $c_m,\dots,c_1$ in reverse by inverting $H_j$ on the piece containing the quantile, capped at the realised successor. Every draw is i.i.d. from the exact conditional, so there is no burn-in, no MH acceptance step, and no mixing loss when empty categories squeeze the cutpoints together.

Weights are Bernstein polynomials of degree 0–3 on each cutpoint's own window (degree 0 = uniform), which keeps every $H_j$ a bounded-degree piecewise polynomial and avoids high-degree cancellation on the tested sizes.

## Guarantees

| | |
| :--- | :--- |
| In theory | The forward recursion is exactly $\int_{c_1<\dots<c_m}\prod_j w_j(c_j)\,dc$; $H_j$ is monotone so inverse-CDF backward sampling is exact. Enforcing $c_j<c_{j+1}$ through the realised successor gives a valid exact block-Gibbs sweep. |
| Where it can break | Requires an anchored, normalizable product prior across cutpoints; a dependent gap prior (e.g. $\exp(-\lambda(c_{j+1}-c_j))$) invalidates the 1D recursion. Very high polynomial degrees / very many breakpoints risk cancellation without higher-precision local bases. Location/scale anchoring is assumed, not fitted. |
| What the harness checks | Analytic ordered volumes ($1/m!$, $m=2,3,4,6$), an exact-arithmetic `Fraction` recursion, and dense breakpoint-aligned midpoint quadrature on block masses (empty-gap and degree 0–3 sweep), threshold CDFs, and a rare-gap marginal probability; sampler support/ordering, KS against exact conditional CDFs, and `shared.gates` T0 (`z=0.42`), T2 start invariance (`SWD=0.0032`), T3 boundedness. Named baseline: independent-window product mass + scalar truncated Gibbs, with ESS compared in both empty-gap and all-occupied regimes. Budget $\le 4{,}000{,}000$ work units, wall $\le 240$ s. |
| Measured (2026-12-09 Colab CPU, last run) | Empty-gap block mass $1.358729167\times10^{-4}$ vs quadrature $1.358729275\times10^{-4}$ (rel err `8.0e-8`); degree 0–3 rel errs `8.0e-8`–`8.2e-8`; max CDF err `3.0e-8`; rare-gap $P(c_3\in[0.40,0.45])=0.1628$ (quadrature) vs `0.1603` (4,000 draws). Backward sampler: 0 ordering/support violations, max KS `0.0146`. Baseline product estimator overcounts by `5.00` (6×); Gibbs ESS `544` vs block ESS `3720` on the empty gap. All-occupied case: Gibbs ESS `1589` vs block `3711` — scalar draws are competitive there. Dependent-prior control: product `0.1667` vs true `0.0907` (`84%` apart). Wall `11.31` s, `743,044` work units, 15/15 checks PASS. |

## Scope of this PoC

This is the central mechanism only; the following issue deliverables are simplified or omitted:

- **Anchored support is fixed to $[0,1]$** with the product-prior normalizing constant reported as the block mass (folded into absolute evidence conceptually, not combined into a full marginal likelihood).
- **Windows are built from idealised utilities** supplied directly to the operator. There is no fitted cumulative-link model, no collapsed-MH step on utilities, and no end-to-end joint ordinal posterior chain. `T2` is claimed for the block sweep conditional on utilities, not for an untested full chain.
- **Weight family** is uniform plus degree 0–3 Bernstein polynomials. Stable bases at high degree/many breakpoints are not stress-tested; the issue's finite-precision-vs-degree sweep is limited to these four degrees on $m=5$.
- **Baseline** is the named "independent-window product + scalar truncated Gibbs" estimator on uniform weights. The "direct cumulative-link likelihoods" comparison is reduced to a probit category-probability normalization check; raw per-draw wall time is reported but not used as a gate (scalar Gibbs is cheaper per sweep when windows are disjoint).
- **Synthetic scale**: $m\le 6$, small hand-built configurations, no real data or large-$m$ rare-event study. The dependent-gap limitation is demonstrated by a negative control (analytic + quadrature), not by implementing an alternative dependent-prior integrator.
- The harness reuses the catalog's `held_in_score`/`held_out_score` columns, redefining them as negative block-mass relative error (empty-gap suite) and negative sampler KS. The commit field is `unknown` because the Colab VM has no git checkout; the numbers are from the real logged run in `results.tsv`.

## Files

- `empty_ordinal_cutpoints.py`: breakpoint-grid polynomial builder, prefix-integral operator, exact conditional CDFs, backward i.i.d. sampler, and scalar truncated-Gibbs baseline. Mutable.
- `harness.py`: analytic / Fraction / dense-quadrature ground truth, degree and empty-category sweeps, sampler and gate checks, ESS comparison, and scoring. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline row plus PoC row from real Colab runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
