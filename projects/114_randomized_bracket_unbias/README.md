# 114 · Randomized Bracket-Level Unbiasing of Normalized Posterior Functionals

Exact finite-sample unbiased estimation of a normalized posterior functional $\mu = \int h f / \int f$ by randomizing the refinement level of a deterministic ratio bracket: the Rhee–Glynn single-term telescoping estimator $H = a_0 + \Delta_L / p_L$, plus the Bernoulli-factory event variant, with explicit $(s, r)$ finite-variance / finite-work regimes.

| | |
| :--- | :--- |
| Output | Scalar functional estimates with replicate diagnostics (`functional`) |
| Exactness tier | `T0`, finite-sample unbiased |
| Status | PoC. 16/16 harness checks on Colab. Unbiasedness and the $(s,r)$ regimes hold; at matched work, deterministic midpoint quadrature beats the randomized estimator by 2–5 orders of magnitude in MSE |
| Score | $-\log_{10}(\mathrm{MSE}(H)\cdot\overline{W})$. Higher is better |

## The idea

Fixed-level quadrature and self-normalized importance sampling return biased estimates of a ratio functional: the bias is the bracket half-width or the $O(1/N)$ ratio bias. Randomized telescoping removes it. Given nested deterministic enclosures $[a_\ell^{\text{lo}}, a_\ell^{\text{hi}}] \ni \mu$ with midpoints $a_\ell$ and verified positive denominator lower bound, draw $L$ with $p_\ell > 0$ and return

$$H = a_0 + \frac{\Delta_L}{p_L}, \qquad \Delta_\ell = a_\ell - a_{\ell-1}.$$

If $\sum_\ell |\Delta_\ell| < \infty$ and $a_\ell \to \mu$, then $\mathbb{E}[H] = \mu$ exactly, at any cap. With $|a_\ell - \mu| \le C2^{-s\ell}$ and level work $O(2^{r\ell})$, choosing $p_\ell \propto 2^{-\gamma\ell}$ makes both

$$\mathbb{E}[W] = \sum_\ell p_\ell W_\ell < \infty \quad (r < \gamma), \qquad \mathrm{Var}(H) = \sum_\ell \frac{\Delta_\ell^2}{p_\ell} < \infty \quad (\gamma < 2s),$$

so a finite-variance, finite-work regime exists exactly when $r < 2s$.

`randomized_bracket_unbias.py` supplies (i) a deterministic ratio-bracket engine over forward-mode **interval** automatic differentiation, (ii) the single-term estimator, (iii) the Bernoulli-factory event variant, and (iv) a censoring-safe resumable replicate logger.

## Mechanism

- **Ratio brackets.** For a panel $[x_0,x_1]$ of width $w$ and $g = hf$, the engine uses the second-order Taylor enclosure $\int g \in w\,g(c) \pm \tfrac{w^3}{24}\sup|g''|$ when the curvature interval is finite, and intersects it with the plain enclosure $w\,g([x_0,x_1])$. On the panel where $g''$ is unbounded (a kink) only the plain enclosure is finite. The numerator and denominator enclosures are divided only when the denominator lower bound is verified positive.
- **Levels.** Level $\ell$ uses $n_\ell = 2^{\rho\ell}$ uniform panels, so per-level target work is $W_\ell = 2n_\ell = O(2^{\rho\ell})$ and $r = \rho$.
- **Single-term estimator.** $p_\ell \propto 2^{-\gamma\ell}$ on $\ell = 1..L_{\max}$; the work of a replicate counts levels $L$ and $L-1$ (constructing the predecessor). With finite support nothing is censored; $H$ is unbiased for $a_{L_{\max}}$, within half the cap width of $\mu$.
- **Event variant (Bernoulli factory, $\mu\in[0,1]$).** Draw $U \sim \mathrm{Unif}(0,1)$ once, build levels while $U$ stays inside the nested, $[0,1]$-clipped bracket, and return $\mathbf{1}[U < \mu]$, which is decided exactly once $U$ leaves the bracket. Level $\ell$ is built with probability $w_{\ell-1}$, so $\mathbb{E}[W] = W_0 + \sum_{\ell\ge1} W_\ell w_{\ell-1}$, finite iff $s > r$. If $U$ is still inside the cap bracket the replicate is censored and logged as such.
- **Kink-safe jets.** On a box containing the kink of $\lvert x\rvert$ the second-derivative enclosure is unbounded (a Dirac mass), which forces the plain enclosure on that panel.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact unbiasedness of $H$ whenever the midpoint sequence converges absolutely; finite variance and finite expected work in the explicit $r < \gamma < 2s$ regime; the event variant has finite expected work iff $s > r$. A cap $L_{\max}$ makes $H$ unbiased for $a_{L_{\max}}$ instead of $\mu$, with residual bias at most half the cap width. |
| Where it can break | Float64 interval arithmetic without outward rounding gives numerical, not machine-certified, brackets; the precision floor limits $L_{\max}$. Sharp near-singularities inflate interval enclosures, so the *certified* convergence exponent can look better than the true one. Heavy-tailed $H$ makes empirical variance unreliable at small replicate counts. |
| What the harness checks | Three families with closed-form $\mu$ (cross-checked by 50-digit decimal and dense quadrature): `smooth_cosine` (held in), `rough_sqrt_kink` with the kink at $1/3$, off the dyadic grid and without symmetry (held out), and a near-singular negative control. 33 brackets contain $\mu$ (`gate_t1_certified_bounds`) with positive denominator bounds; measured $s$, $r$; `gate_t0_finite_unbiased` on 4000 single-term replicates per family; log-slopes of the series terms $p_\ell W_\ell$ and $\Delta_\ell^2/p_\ell$ both negative at $\gamma=2.5$; on the idealized negative-control sequence ($2s \le r$) no $\gamma$ on a grid over $[0,3]$ makes both negative; event variant T0 with empirical mean work matching $\mathbb{E}[W]$, and on the negative control empirical work that keeps growing with the cap; logger resumed mid-run gives a log identical to an uninterrupted one, censored rows included. Baselines at matched work: midpoint-rule quadrature and SNIS. |
| Measured | Colab, 3.6 s. Smooth: $s=2.014$ (analytic 2), $r=1.000$, T0 $z=0.50$, MSE $1.39\times10^{-8}$ at mean work 122.7, p99 work 384; summable for $\gamma \in [1.1, 3.0]$ on the grid. Rough: $s=1.647$ (analytic 1.5), T0 $z=1.24$, MSE $2.28\times10^{-4}$ at mean work 7.7, p99 work 24. Negative control: idealized $s=0.27$ (analytic 0.2, pre-asymptotic), $2s=0.54 \le r=1$; no valid $\gamma$. Event variant: smooth $z=0.55$, work 32.8 vs $\mathbb{E}[W]=32.5$; rough $z=0.14$, work 12.8 vs 12.8; negative control mean work 143 / 1133 / 8481 at caps 8 / 12 / 16 (theory 146 / 1104 / 9082), 2.1% censored at cap 16. |

## Baseline comparison

At matched mean work; score $-\log_{10}(\mathrm{MSE}\cdot \overline{W})$:

| Family | Midpoint-rule quadrature | SNIS | Randomized telescoping |
| :--- | :--- | :--- | :--- |
| smooth | MSE $7.05\times10^{-11}$ ($n=122$), score **8.07** | MSE $1.23\times10^{-3}$, score 0.82 | MSE $1.39\times10^{-8}$, score 5.77 |
| rough | MSE $2.05\times10^{-9}$ ($n=7$), score **7.84** | MSE $1.06\times10^{-2}$, score 1.07 | MSE $2.28\times10^{-4}$, score 2.76 |

The randomized estimator removes bias exactly and beats SNIS, but on these 1-D families plain quadrature at the same work is far more accurate: its bias is much smaller than the randomized estimator's variance. This is the limit the issue itself names ("direct quadrature can beat randomization for a single query"). Unbiasedness pays off only when many independent replicates are averaged or combined downstream, which this PoC does not test.

## Scope of this PoC

- Only one-dimensional test families on $[0,1]$; no posterior targets from `shared/targets.py` and no coupled MCMC (#10) comparison.
- Interval arithmetic is float64 without outward rounding: the brackets are numerical enclosures, not machine-certified ones. Arbitrary precision and exact residual termination are replaced by a hard cap plus a residual-bias bound.
- The negative control $2s \le r$ is studied on the **idealized** bracket sequence (midpoint-rule ratio $\int x f/\int f$ with exact residual widths from the closed-form primitive, $\varepsilon = 2^{-40}$, intersected level by level so it is nested). For bounded densities, interval enclosures cannot certify $s<1$, so the certified bracket measures $s=1.56$ and masks the failure; this masking is itself reported.
- The resumable logger is exercised by an interrupt-and-resume check on event replicates (which include censored ones); the main replicate runs are in-memory. Work is counted in target evaluations, not wall-clock latency, and there are no hard deadlines.

## Files

- `randomized_bracket_unbias.py`: interval/Jet AD, bracket engine, single-term and Bernoulli-factory event estimators, series-slope diagnostics, and the resumable replicate logger. Mutable.
- `harness.py`: three test families with analytic $\mu$, references (closed form, 50-digit decimal, graded dense quadrature), valid-regime and negative-control checks, T0 gates, baselines and score. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from Colab runs. The 2026-12-09T00:53 rows predate the review fixes (SNIS baseline, symmetric rough family); the 08:51 rows are current (`git_commit` is `unknown` because the runner has no git checkout).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
