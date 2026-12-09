# 113 · Exact Prefix-Integral Marginalization of Ordered Cutpoints Across Empty Ordinal Categories

This PoC computes the exact mass of the whole ordered cutpoint block in an Albert–Chib cumulative ordinal model and draws i.i.d. block samples given the utilities. The method covers runs of empty categories whose cutpoints share one feasible window.

| | |
| :--- | :--- |
| Output | Exact block integral + conditional CDFs (`functional`) composing into i.i.d. block draws |
| Exactness tier | `T0` for the block integral and backward draws given utilities; `T2` for the block update inside a Gibbs sweep |
| Status | PoC. 7/7 checks pass. The block mass is exact to $\le 6\times10^{-16}$ relative error. Per unit of wall time, scalar truncated Gibbs gives 60–800× more effective samples than the backward sampler. |
| Score | Held-in: $-$relative block-mass error on config (8 cutpoints, 5 empty categories), degree-3 prior: PoC −3e-16, baseline (importance sampling, same wall time) −0.283. Held-out: $\log_{10}$ ESS/s on (12, 9): PoC 1.72, baseline (scalar Gibbs) 3.52. Higher is better |

## The idea

Given utilities $v$ and labels $y$, $c_j\in[L_j,U_j]$ with $L_j=\max\{v_i:y_i\le j\}$ and $U_j=\min\{v_i:y_i>j\}$. Empty categories give several cutpoints the same window. The prior is an ordered product prior on the anchored support [0, 1], $p(c)\propto\mathbf 1_{c_1<\dots<c_m}\prod_j b_j(c_j)$, where each $b_j$ is a fixed Bernstein polynomial on [0, 1]. With $w_j=b_j\mathbf 1_{[L_j,U_j]}$:

$$H_0=1,\qquad H_j(t)=\int_0^t w_j(s)H_{j-1}(s)\,ds .$$

Each $H_j$ is a piecewise polynomial on the breakpoints $\{0,1\}\cup\{L_j,U_j\}$. $H_m(1)$ is the block mass, and $H_j(s)/H_j(c_{j+1})$ is the conditional CDF of $c_j$. Inverting it for $j=m,\dots,1$ gives exact i.i.d. block draws.

## Guarantees

| | |
| :--- | :--- |
| In theory | The recursion equals $\int_{c_1<\dots<c_m}\prod_j w_j$. Backward inversion samples the exact conditional. |
| Where it can break | Needs a product prior with fixed anchoring. A dependent gap prior such as $e^{-\lambda(c_{j+1}-c_j)}$ couples consecutive cutpoints, and the one-dimensional recursion no longer applies; it would need a recursion over pairs. High degree or many breakpoints could lose precision (not seen up to piecewise degree 48 here). |
| What the harness checks | Ordered volume $1/m!$. Mass against an exact rational (`Fraction`) recursion for configs (m, r) ∈ {(5,0), (5,2), (8,5), (12,9)} with prior degree 0 and 3. Mass, CDFs and a rare event against independent midpoint quadrature, with the prior evaluated in Bernstein form. Backward draws: ordering and support, CDF against exact conditional CDFs, and an interval probability against quadrature. An importance-sampling mass estimate is unbiased around the exact mass (`gate_t0_finite_unbiased(...).passed`). The scalar Gibbs baseline samples the same law. |

## Measured (Colab CPU, wall 8 s)

- **Precision sweep.** Relative error against exact rational arithmetic is 0 to $6.2\times10^{-16}$ on all 8 (config, degree) cases, including 10 cutpoints sharing one window with a degree-3 prior.
- **Quadrature.** Mass relative difference $1.6\times10^{-6}$ and CDF difference $5\times10^{-7}$; both are quadrature error. Rare event $P(c_8\le L+0.05)$: exact $1.7388\times10^{-7}$ vs quadrature $1.7394\times10^{-7}$. Monte Carlo would need about $6\times10^8$ draws for 10% error.
- **Sampler.** Max CDF error 0.0126 (n = 4000). Interval probability: draws 0.1880 vs quadrature 0.1806 (SE 0.0061).
- **Mass at equal wall time** (one operator build, 1.7 ms). Exact relative error $3\times10^{-16}$; importance sampling with 4000 draws has mean relative error 0.283.
- **Sampling cost.** Uniform prior, one chain. Every block draw rebuilds the operator, because in a full sampler the utilities change every sweep.

| m | empty r | ESS/draw block | ESS/sweep Gibbs | ms per block draw | ms per Gibbs sweep | ESS/s block | ESS/s Gibbs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0 | 0.91 | 0.949 | 3.87 | 0.0050 | 236 | 191,709 |
| 5 | 2 | 1.00 | 0.331 | 3.74 | 0.0051 | 268 | 65,308 |
| 8 | 5 | 0.83 | 0.110 | 6.97 | 0.0081 | 120 | 13,508 |
| 12 | 9 | 0.66 | 0.039 | 12.60 | 0.0119 | 52 | 3,288 |

Gibbs mixing worsens fast as empty categories grow: ESS per sweep falls from 0.95 to 0.04. The block draws are i.i.d. by construction. Their ESS/draw values below 1 are noise in `min_ess`, which takes the minimum over all coordinates: a shuffled i.i.d. sample scores 0.80–0.94. Still, a Gibbs sweep is about 1000× cheaper than an operator rebuild plus a 60-step bisection in numpy. So Gibbs wins on ESS per second in every tested case, by 60× at (12, 9). Gibbs ESS/s falls about 3.5× per added group of three empty categories, so a crossover would need far longer empty runs or a compiled block sampler. The exact operator's clear advantages are the block mass and tail probabilities. It beats importance sampling by 15 orders of magnitude in error at equal time and gives rare-event probabilities that sampling cannot reach.

### Changes in this revision

- **Data-dependent prior (confirmed).** The Bernstein prior was defined on each cutpoint's own window $[L_j,U_j]$, so it changed with the utilities. The harness's "independent" quadrature copied the same definition. The prior is now fixed on [0, 1].
- **Unfair ESS comparison (confirmed).** The old check compared 4000 i.i.d. draws with 1800 Gibbs sweeps, ignored cost, and gated on `ess_block > 1.2*ess_gibbs`. The headline mass baseline was the ordering-blind product $\prod_j(U_j-L_j)$, a strawman (rel. err 5.0). Now the comparison is ESS per second with equal accounting, plus importance sampling for the mass at equal wall time.
- **Removed checks that could not fail.** T2 "start invariance" between two i.i.d. batches, T3 boundedness of values in [0, 1], probit category probabilities summing to 1, the "occupied case" check that passed when ESS was finite, and a dependent-prior "negative control" that never ran the method.
- **Rewritten in numpy.** Per-call JAX compilation made each new window configuration slow. Windows now come from utilities (`windows_from_utilities`). The exact rational reference now covers polynomial priors.

## Scope of this PoC

- The block update is not embedded in a full ordinal sampler: no utility updates, no collapsed MH step, and no fitted cumulative-link model.
- The anchoring to [0, 1] is assumed, and the prior normaliser is not folded into an evidence.
- The scalar Gibbs baseline covers the uniform prior only.
- Synthetic utilities, at most 12 cutpoints, Bernstein degree at most 3.
- Dependent gap priors are documented above as a limit, not implemented.

## Files

- `empty_ordinal_cutpoints.py`: windows from utilities, prefix operator, conditional CDFs, backward sampler, scalar Gibbs baseline.
- `harness.py`: exact rational and quadrature references, checks, cost comparison, scores.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from the Colab run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
