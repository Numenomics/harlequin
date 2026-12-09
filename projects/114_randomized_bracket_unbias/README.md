# 114 · Randomized Bracket-Level Unbiasing of Normalized Posterior Functionals

Exact finite-sample unbiased estimation of a normalized posterior functional $\mu = \int h f / \int f$ by randomizing the refinement level of a deterministic ratio bracket: the Rhee–Glynn single-term telescoping estimator $H = a_0 + \Delta_L / p_L$, plus the event-probability (uniform-$U$) variant, with explicit $(s, r)$ finite-variance / finite-work regimes.

| | |
| :--- | :--- |
| Output | Scalar functional estimates with replicate diagnostics (`functional`) |
| Exactness tier | `T0`, finite-sample unbiased |
| Status | PoC. 17/17 harness checks on Colab. Smooth family $s=2.01 > r=1$, T0 $z=0.50$; rough family $s=1.64 > r=1$, T0 $z=1.05$ |
| Score | $-\log_{10}(\mathrm{MSE}(H)\cdot\overline{W})$. Higher is better |

## The idea

Fixed-level quadrature and self-normalized importance sampling return biased estimates of a ratio functional: the bias is the bracket half-width or the $O(1/N)$ ratio bias. Randomized telescoping removes it. Given nested deterministic enclosures $[a_\ell^{\text{lo}}, a_\ell^{\text{hi}}] \ni \mu$ with midpoints $a_\ell$ and verified positive denominator lower bound, draw $L$ with $p_\ell > 0$ and return

$$H = a_0 + \frac{\Delta_L}{p_L}, \qquad \Delta_\ell = a_\ell - a_{\ell-1}.$$

If $\sum_\ell |\Delta_\ell| < \infty$ and $a_\ell \to \mu$, then $\mathbb{E}[H] = \mu$ exactly, at any cap. With $|a_\ell - \mu| \le C2^{-s\ell}$ and level work $O(2^{r\ell})$, choosing $p_\ell \propto 2^{-\gamma\ell}$ makes both

$$\mathbb{E}[W] = \sum_\ell p_\ell W_\ell < \infty \quad (r < \gamma), \qquad \mathrm{Var}(H) = \sum_\ell \frac{\Delta_\ell^2}{p_\ell} < \infty \quad (\gamma < 2s),$$

so a finite-variance, finite-work regime exists exactly when $r < 2s$.

`randomized_bracket_unbias.py` supplies (i) a deterministic ratio-bracket engine over forward-mode **interval** automatic differentiation, (ii) the single-term estimator, (iii) the event variant, and (iv) a censoring-safe resumable replicate logger.

## Mechanism

- **Ratio brackets.** For a panel $[x_0,x_1]$ of width $w$ and $g = hf$, the engine uses the second-order Taylor enclosure $\int g \in w\,g(c) \pm \tfrac{w^3}{24}\sup|g''|$ when the curvature interval is finite, and intersects it with the plain enclosure $w\,g([x_0,x_1])$. On the panel where $g''$ is unbounded (a kink) only the plain enclosure is finite. The numerator and denominator enclosures are divided only when the denominator lower bound is verified positive.
- **Levels.** Level $\ell$ uses $n_\ell = 2^{\rho\ell}$ uniform panels, so per-level target work is $W_\ell = 2n_\ell = O(2^{\rho\ell})$ and $r = \rho$.
- **Single-term estimator.** $p_\ell \propto 2^{-\gamma\ell}$ on $\ell = 1..L_{\max}$; the work of a replicate counts levels $L$ and $L-1$ (constructing the predecessor).
- **Event-probability variant.** Draw $U \sim \mathrm{Unif}(0,1)$ once, refine while $U$ stays inside the nested bracket, and return $a_0 + \sum_{\ell=1}^{\tau}\Delta_\ell / w_{\ell-1}$. Since $\mathbb{P}(\tau \ge \ell) = w_{\ell-1}$, this is unbiased and $\mathbb{E}[W] = W_0 + \sum_{\ell\ge1} W_\ell w_{\ell-1}$, finite iff $s > r$.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact unbiasedness of $H$ whenever the midpoint sequence converges absolutely; finite variance and finite expected work in the explicit $r < \gamma < 2s$ regime; the event variant has finite expected work iff $s > r$. A cap $L_{\max}$ makes $H$ unbiased for $a_{L_{\max}}$ instead of $\mu$, with residual bias at most half the cap width. |
| Where it can break | Float64 interval arithmetic without outward rounding gives numerical, not machine-certified, brackets; the precision floor limits $L_{\max}$. Sharp near-singularities inflate interval enclosures, so the *certified* convergence exponent can look better than the true one. Heavy-tailed $H$ makes empirical variance unreliable at small replicate counts. |
| What the harness checks | 33 brackets contain $\mu$ (`gate_t1_certified_bounds`, 0 violations) and all denominator lower bounds are $>0$; measured $s$ and $r$ with $2s>r$; `gate_t0_finite_unbiased` (`tol_sigma=3`) on 4000 single-term replicates for both held-in and held-out families; work and variance tail sums both decreasing in the valid regime; in the negative control ($2s \le r$) both tail ratios exceed 1 for some $\gamma$; event variant T0 and finite truncated work when $s>r$, geometric growth when $s<r$; cap residual within the cap width; logger resumes without dropping censored rows. |
| Measured | Smooth family: $s=2.014$ (analytic 2), $r=1.000$, T0 $z=0.499$, $\mathrm{MSE}=1.39\times10^{-8}$ at mean work 122.7, zero censoring. Rough family: $s=1.642$ (analytic 1.5), $r=1.000$, T0 $z=1.050$, $\mathrm{MSE}=3.27\times10^{-2}$ at mean work 7.7. Negative control: idealized $s=0.202$, so $2s=0.404 \le r=1$; work and variance term ratios are both 1.23 at $\gamma=0.7$. Event variant: smooth truncated $\mathbb{E}[W]=32.5$ vs empirical 32.8, T0 $z=0.199$; negative control grows $1.75\times$ per level. Wall time 6.87 s. |

## Baseline comparison

SNIS at matched mean work ($-\log_{10}(\mathrm{MSE}\cdot n)$):

| Family | SNIS | Randomized telescoping |
| :--- | :--- | :--- |
| smooth (`smooth_cosine`) | MSE $1.20\times10^{-3}$, $n=122$, score 0.836 | MSE $1.39\times10^{-8}$, mean work 122.7, score 5.768 |
| rough (`rough_sqrt_kink`) | MSE $1.09\times10^{-2}$, $n=8$, score 1.058 | MSE $3.27\times10^{-2}$, mean work 7.7, score 0.601 |

The smooth family clearly favors the unbiased randomized estimator. On the rough family SNIS wins, but at $n=8$ matched-work SNIS is itself extremely noisy and biased, so this comparison is weak; the randomized estimator is still T0-consistent there.

## Scope of this PoC

- Only one-dimensional test families on $[0,1]$; no posterior targets from `shared/targets.py` and no coupled MCMC (#10) comparison.
- Interval arithmetic is float64 without outward rounding: the brackets are numerical enclosures, not machine-certified ones. Arbitrary precision and exact residual termination are replaced by a hard cap plus a residual-bias bound.
- The negative control $2s \le r$ is studied on the **idealized** bracket sequence (midpoint sums with exact residual widths from the closed-form primitive, $\varepsilon = 2^{-40}$). For bounded densities, interval enclosures cannot certify $s<1$, so the certified bracket measures $s=1.56$ and masks the failure; this masking is itself reported.
- The resumable logger is implemented and exercised by a resumption check, but the main replicate runs are in-memory. No replicate hit the level cap, so censoring is zero in the logged runs; the logger preserves censored rows if any occur.
- Baseline is SNIS only; direct deterministic quadrature at the same work is reported implicitly through the bracket levels.

## Files

- `randomized_bracket_unbias.py`: interval/Jet AD, bracket engine, single-term and event estimators, tail-sum diagnostics, and the resumable replicate logger. Mutable.
- `harness.py`: three test families with analytic $\mu$, references (closed form, 50-digit decimal, graded dense quadrature), valid-regime and negative-control checks, T0 gates, and score. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from the Colab runs (the runner has no git metadata, so the source commit SHA was filled into the `git_commit` column).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
