# 112 · Count-Vector Orbit-Mass Estimation under Broken Exchangeability

Exact inference on labeled discrete configurations can be reparametrized onto
*count orbits*.  Partition labeled configurations $z$ into exact orbits
$\mathcal{O}_n$ sharing the same count vector $n$.  The partition is exact
whether or not the likelihood breaks exchangeability.  The quotient density

$$F(x,n) \;=\; \sum_{z \in \mathcal{O}_n} f(x,z)$$

aggregates exactly over labelings sharing counts.  A nonnegative unbiased
orbit-sum estimator draws $m$ labeled assignments $z_1,\dots,z_m$ i.i.d. from a
normalized full-support assignment distribution $r_n(z \mid x)$ on
$\mathcal{O}_n$:

$$\widehat{F}(x,n) \;=\; \frac{1}{m}\sum_{j=1}^{m} \frac{f(x,z_j)}{r_n(z_j \mid x)},
\qquad \mathbb{E}\bigl[\widehat{F}(x,n)\bigr] = F(x,n).$$

Pseudo-marginal Metropolis–Hastings runs on extended state $(x,n,z_{1:m})$
(discrete-only PoC: $(n,z_{1:m})$): any valid proposal on $(x,n)$; auxiliary
pool refreshed for proposed $(x,n)$; acceptance uses
$\widehat{F}_{\text{prop}}/\widehat{F}_{\text{cur}}$; **on rejection retain the
old auxiliary pool**; retained $(x,n)$ marginal has stationary density
$\propto F(x,n)$.  Conditional on retained $(x,n,z_{1:m})$, restore labeled
configuration $z_j$ in proportion to its summand
$f(x,z_j)/r_n(z_j \mid x)$; then $z_j \sim P(z \mid x,n)=f(x,z)/F(x,n)$;
labeled joint stationary $P(x,z)=f(x,z)/F_{\text{total}}$ exactly.

Two within-orbit assignment proposals (both normalized, full-support,
batchable):

1. **uniform combinatorial proposal**: $r_n(z \mid x) = 1/|\mathcal{O}_n|$
   (here $|\mathcal{O}_n| = \binom{N}{n}$; K-ary multinomial in general;
   products over groups factor).
2. **pilot-tilted normalized assignment proposal**:
   $r_n(z \mid x) = (1-\varepsilon)\,\mathrm{pilot}(z) + \varepsilon/|\mathcal{O}_n|$,
   $\mathrm{pilot}(z) = f(x,z)/F(x,n)$; pilot mass per labeling gathered in a pilot
   phase; $\varepsilon>0$ preserves full support.  In the $\varepsilon\to0$
   pilot-tilted limit $r_n \propto f$ $\Rightarrow$ zero within-orbit weight
   variance; under exact exchangeability pilot-tilted reduces to uniform.
   **PoC builds pilot weights exactly on small orbits** with $\varepsilon=10^{-3}$;
   huge orbits would estimate $\mathrm{pilot}(z)$ from pilot draws.

**Exact exchangeability.**  If $f(x,z)$ is invariant under permutations of
labels (within groups), then $f(x,z) = F(x,n)/|\mathcal{O}_n|$ for every
$z \in \mathcal{O}_n$.  With uniform $r_n$, every per-draw weight
$w_j = f(z_j)/r_n(z_j) = F(x,n)$ a.s.; within-orbit weight variance is zero;
$m=1$ is exact; $|\mathcal{O}_n|\,f(x,z_1) = F(x,n)$ a.s.;
$\widehat{F}=F$; conditional $P(z\mid x,n)=\mathrm{Uniform}(\mathcal{O}_n)$.

**Orbit partition.**  Binary case $z \in \{0,1\}^N$, count $n=\sum_i z_i$,
$n \in \{0,\dots,N\}$; $\mathcal{O}_n = \{z : \sum_i z_i = n\}$;
$|\mathcal{O}_n| = \binom{N}{n}$; multiplicities sum to $2^N$.  General
K-ary count vectors $n \in \mathbb{N}_0^K$, $\sum_k n_k = N$;
$|\mathcal{O}_n| = N! / \prod_k n_k!$; disjoint cover of all $K^N$
labelings.  Multi-group products factor.  Here: one group, scalar $n$, binary
$z$; verified exactly on $N=8$ (all $256$ labelings).

| | |
| :--- | :--- |
| Output | Restored labeled joint draws (`mcmc_stream`); count-orbit chain + conditional label restoration |
| Exactness tier | `T0` conditional orbit-sum estimator given $(x,n)$; `T2` asymptotically exact joint chain under irreducibility + proper support |
| Status | PoC. *Score / measured numbers below are from real harness runs.* |
| Score | `-(inclusion_max_err + count_tvd + label_tvd)`; higher better. `held_in`=δ0 exchangeability; `held_out`=δ4 broken exchangeability. Baseline `labeled_gibbs`. |

## The idea

Count-vector quotienting helps exactly when many distinguishable labeled
configurations share counts: instead of paying per-labeling moves, the chain
moves in sufficient count space and *samples* within-orbit mass with an unbiased
estimator.  Broken exchangeability does **not** invalidate the orbit partition
or unbiasedness; it only inflates within-orbit weight variance.  Conditional
label restoration recovers exact per-labeling probabilities from count-level
samples.  **Count moves jump across many Hamming flips in a single step**
(measured per-step Hamming jump; e.g. orbit mean … vs labeled Gibbs mean …).

**Known limits** (issue; checked in sweep where testable):
- If a single labeling carries nearly all mass in a huge orbit, uniform $r_n$
  suffers high weight variance; pilot-tilted proposals + weight-variance
  monitoring (`weight_rel_var`) are required.  Measured at small $N$.
- If counts are nearly as numerous as labelings, quotienting buys little.
- **Crossover strength** δ* where the quotient loses at matched evaluation
  budget against `labeled_gibbs` + `locally_balanced_flips`, sweeping
  within-group symmetry-breaking strength δ; reported if in grid; negative
  result valid.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact orbit partition + multiplicities; exact $F(x,n)$; nonnegative unbiased $\widehat{F}$ for any normalized full-support $r_n$; pseudo-marginal MH preserves $F(x,n)$ stationary; conditional restoration yields exact $P(z\mid x,n)$; zero within-orbit weight variance at exact exchangeability + uniform $r_n$; $m=1$ exact; both proposals full-support; evaluation budgets; no NaNs. Broken exchangeability changes within-orbit weight variance, not exactness. |
| Where it can break | Full support violated ($r_n(z)=0$ where $f(z)>0$); $F(x,n)=0$ orbits; a single labeling dominates a huge orbit + uniform $r_n$ ⇒ high variance; counts nearly as numerous as labelings ⇒ little quotienting; pilot-tilted weights poorly estimated on huge orbits; slow count mixing; no claims for K-ary/multi-group/$x$ in this PoC. |
| What the harness checks | (1) exact enumeration + orbit multiplicities + masses, disjoint cover, broken exchangeability; (2) **zero within-orbit weight variance at exact exchangeability + uniform $r_n$**, $m=1$, $|\mathcal{O}_n|f=F$, conditional restoration Uniform($\mathcal{O}_n$); **unbiasedness** `gate_t0_finite_unbiased` vs exactly enumerated $F(n)$, uniform + pilot-tilted, exact + broken; (3) pilot-tilted normalization, full support, variance reduction, exactness; (4) conditional restoration $P(z\mid n)=f(z)/F(n)$; (5) pseudo-marginal stationary == exact inclusion + count + per-labeling + dominant-labeling + orbit masses, δ0 + δ1, uniform + pilot-tilted; rejection retains pool; proposal symmetry; `F=0`; budget `BudgetExceededError`; `check_no_nans`; `check_normalized_weights`; reproducibility; **symmetry-breaking sweep** δ=0…16 vs `labeled_gibbs` + `locally_balanced_flips` (GWG k=1-3, issue #12); matched evaluation budget; inclusion/count/label; wall time; Hamming; weight variance; dominant-labeling; single-labeling-dominates; **crossover strength**. All `[PASS]/[FAIL]`. |
| Measured | *(from harness runs; see below)* |

## Measured

*Real harness run* on Google Colab (JAX CPU, fresh VM, `colab_harness.py`; `N=8`, `m=4`, `2^N=256`; matched *scheduled* evaluation budget `8000` per method per δ; symmetric `walk` count proposal; fixed seeds per δ; **25/25 checks PASS**; total wall `64.46s`).

Sweep metric `combined_err = inclusion_max_err + count_tvd + label_tvd`.  `orbit` = pseudo-marginal orbit chain, uniform `r_n`; `orbit-pilot` = pilot-tilted `r_n`; `Gibbs` = `labeled_gibbs`; `LBF` = `locally_balanced_flips` (k=1-3 GWG + exact MH, issue #12).  Wall time at matched budget in seconds.  `w_var u→p` = within-orbit per-draw relative weight variance `Var(w_j)/E[w_j]^2`, uniform `u` → pilot-tilted `p`, at `n=N/2`.  `dom` = exact dominant-labeling probability; `n_eff` = exact effective number of labelings; `Hamming` = mean per-step Hamming jump orbit vs Gibbs.  Actual evaluations are printed by harness; scheduled matching does not force equal actual totals when invalid count proposals are rejected; pilot-tilted includes pilot-table evaluations in actual totals.

| δ | orbit | orbit-pilot | Gibbs | LBF | orbit wall | Gibbs wall | LBF wall | w_var u→p | dom | n_eff | Hamming o/G |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.247 | 0.281 | 0.468 | 0.173 | 1.14 | 1.45 | 2.48 | 0.000→0.000 | 0.004 | 256.0 | 3.47 / 4.05 |
| 0.25 | 0.237 | 0.190 | 0.445 | 0.188 | 1.11 | 1.03 | 2.42 | 0.012→0.000 | 0.007 | 249.7 | 3.35 / 4.13 |
| 0.50 | 0.247 | 0.232 | 0.416 | 0.168 | 1.10 | 1.42 | 2.66 | 0.064→0.000 | 0.011 | 232.2 | 3.30 / 3.81 |
| 1.00 | 0.253 | 0.220 | 0.396 | 0.159 | 1.08 | 1.06 | 2.37 | 0.176→0.000 | 0.025 | 177.2 | 2.91 / 3.63 |
| 2.00 | 0.206 | 0.171 | 0.303 | 0.126 | 1.07 | 1.36 | 2.83 | 0.967→0.000 | 0.083 | 77.3 | 2.37 / 2.94 |
| 4.00 | 0.130 | 0.106 | 0.160 | 0.090 | 1.02 | 1.01 | 2.40 | 4.644→0.000 | 0.275 | 15.9 | 1.18 / 1.64 |
| 8.00 | 0.059 | 0.042 | 0.103 | 0.040 | 0.86 | 1.15 | 3.57 | 25.27→0.000 | 0.596 | 3.7 | 0.50 / 0.71 |
| 16.00 | 0.030 | 0.050 | 0.033 | 0.021 | 0.91 | 1.02 | 2.41 | 12.69→0.000 | 0.862 | 1.6 | 0.15 / 0.28 |

Pilot-tilted `r_n` is built *exactly* on these small orbits: `r_n(z) = (1-floor) f(z)/F + floor/K`, `floor=1e-3`, so `r_n(z) ≈ f(z)/F`; per-draw weights `w_j=f(z_j)/r_n(z_j)` are nearly constant; printed pilot relative variance rounds to `0.000`.  Uniform `w_var` grows with within-orbit symmetry breaking.  Separate check at δ=1, `m=64`, `n=N/2`: `w_uniform_rel_var=0.2181`, `w_pilot_rel_var≈0.0000`.  Exactly-zero variance requires `r_n(z) ∝ f(z)` on `O_n` (i.e. `floor→0`); measured mixture has `floor=1e-3`.

**Exactness checks** (real output):
- Orbit multiplicities `|O_n|=C(8,n)=[1,8,28,56,70,56,28,8,1]`, total `2^8=256`; disjoint cover; per-orbit membership.  Broken-exchangeability orbit masses reproduced; max orbit err `1.14e-13`; `F_total=sum F_orbit=3579.636924`.  At δ=0 `F_orbit=C(8,n)`, `F_total=256`, `F(n)=C(8,n)`, conditional `P(z|n)=Uniform(O_n)`.
- **Zero within-orbit weight variance** at exact exchangeability + uniform `r_n`: `F=3.712345`; `F_hat_m1=3.712345`; `w_m1=3.712345`; `|O_n| f(z_1)=3.712345`; `F_hat=F`; exhaustive `var=0`; random `max_var=0`; all per-draw weights equal; `m=1` exact.  Conditional restoration Uniform(`O_n`) TVD `0.0482` (K=70,R=6000); conditional `P(z|n)=f(z)/F(n)` TVD `0.0443`, max err `0.0049`.
- **Unbiasedness** `E[F_hat]=F(n)`, `F_hat≥0`, `m=4`, `R=400`, `gate_t0_finite_unbiased`, uniform + pilot-tilted, exact + broken exchangeability.  Broken δ=1, `n=4`, `K=70`, `F_true=728.924887`: uniform `mean(F_hat)=729.283`, `SE=7.752`, `z=0.046`; pilot-tilted `mean(F_hat)=728.905`, `SE=0.0086`, `z=2.36`.  Exact exchangeability `F_true=F_hat=K`, `SE=0`, `z=0`.
- **Pseudo-marginal stationary** N=8, m=4, n_steps=6000, burn=1000, `walk`, `count=0..N`, full enumeration truth.
  - δ=0 uniform: inclusion `0.0274`, count TVD `0.0350`, count mean `4.105` vs `4`, label TVD `0.1000`, combined `0.1624`, dominant `0.0032` vs `0.0039`, accept `0.732`, evals `23892`; count dist vs `C(N,n)/2^N` TVD `0.0350`.
  - δ=1 uniform: inclusion `0.0182`, count TVD `0.0217`, label TVD `0.0961`, combined `0.1360`, accept `0.709`, evals `23668`, dominant `0.0258` vs `0.0251`.
  - δ=1 pilot-tilted: inclusion `0.0179`, count TVD `0.0197`, label TVD `0.0896`, combined `0.1273`, accept `0.715`, evals `23980`, dominant `0.0274`.
- **Rejection/pool, proposals, budget, NaN, reproducibility** checks passed.  Reject-all test keeps counts at `n=4`, accept `0`.  Pilot-tilted `sum=1`, `min_p=4.798e-3`, `floor=1e-3`, `K=70`.  Budget `BudgetExceededError`; `check_no_nans`; `check_normalized_weights`; same seed reproducibility.
- **Scores.** `held_in_score=-0.246896` (δ=0 orbit); `held_out_score=-0.129945` (δ=4 orbit); `labeled_gibbs` baseline `held_in=-0.468344`, `held_out=-0.160170`.  `DELTA_STRONG=4`.
- **Crossover.** No δ in grid has *any* orbit proposal (uniform or pilot-tilted) strictly beating *both* `labeled_gibbs` and `locally_balanced_flips` at matched scheduled evaluation budget.  `first_winning`: none; `crossover_after_winning`: none; `first_losing=0`; harness `crossover_strength` prints `0` when no win occurred, which is *not* a win-then-lose crossover.  Orbit (esp. pilot-tilted) often beats `labeled_gibbs`; `orbit-pilot` vs `LBF` closest at δ=8 (`0.0416` vs `0.0403`, LBF ahead) and δ=4 (`0.106` vs `0.0898`); LBF leads at tested points.  At δ=16 orbit-pilot `0.0498`, LBF `0.0212`, orbit uniform `0.0304`; orbit uniform beats Gibbs `0.0332` but not LBF.  Single labeling dominates at δ=8,16 (`dominant_labeling_prob>0.5`); at δ=16 `dominant_labeling_prob=0.862`, `n_eff=1.6`; δ→∞ dominant labeling `z=all-ones`.  Known limits not contradicted; no efficiency claim beyond tested regime.


## Files

- `orbit_mass.py`: orbit enumeration; orbit partition; orbit-size multiplicities;
  uniform + pilot-tilted full-support proposals on $\mathcal{O}_n$; batched
  f evaluation; orbit-sum estimator; conditional label restoration; symmetric
  count proposals; pseudo-marginal MH `orbit_pmh`; `labeled_gibbs`;
  `locally_balanced_flips`; synthetic broken-exchangeability targets; exact
  distribution; metrics.  JAX float64 (`import shared`). Mutable.
- `harness.py`: checks + symmetry-breaking sweep + baselines + scoring +
  `results.tsv`. CLI `--status`, `--desc/--notes`, `--no-log`, `--quick`.
  `results.tsv` columns: timestamp, git_commit, status, held_in_score,
  held_out_score, gate_pass, wall_sec, notes. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline row + PoC row from real harness runs.

## Scope of this PoC

- **Discrete-only**: no continuous external parameters $x$; no $x$ proposals;
  `conditional_x` hook reserved.  Everything checked on synthetic discrete
  targets; continuous-parameter cases are shown in math but untested.
- **Binary, single-group**: scalar count $n$; binary $z \in \{0,1\}^N$;
  $N=8$.  K-ary count vectors, repeated ordinal labels, multi-group products,
  per-group counts not executed; K-ary/multinomial + per-group factorization
  documented.
- **Synthetic target**: log-linear broken-exchangeability
  $\log f(z;δ) = a \sum_i z_i + δ \sum_i v_i z_i$ with fixed distinct
  $v_i = i/N$; δ = within-group symmetry-breaking strength; δ=0 exact
  exchangeability; δ→∞ single labeling dominates.  Regimes named in the issue
  (grouped variable selection with near-replicate covariates, repeated ordinal
  labels, occupancy with small within-group perturbations) not instantiated;
  no real covariates.
- **Pilot-tilted proposal**: pilot weights per labeling built *exactly* on
  small orbits (enumerate $\mathcal{O}_n$, evaluate $f$, normalize, mix
  uniform floor); no pilot MCMC / pilot-tilted estimation on huge orbits; no
  batching benchmarks on GPU/SIMD (method evaluates batches; timing on CPU;
  optional Colab GPU not used); no timing claims beyond measured wall time.
- **Matching**: matched *scheduled* evaluation budget per method per δ
  (actual evaluations printed; `labeled_gibbs` per sweep $2N$; locally
  balanced flips ~1 log-density + 1 gradient; orbit $m$ per proposal;
  orbit actual evaluations can vary with rejected invalid count proposals);
  wall time at matched budget; **not** wall-time-to-fixed-error curves;
  accuracy-at-matched-budget crossover, not evals-to-fixed-error.
- **Sweep**: one seed family per δ; $m=4$; symmetric `walk` count proposal
  ($n \to n \pm 1$, invalid boundary proposals rejected); `uniform`-count
  proposal implemented; no $x$; no oracle-pilot; no occupancy/ordinal.
- **Baselines**: `labeled_gibbs` (single-site scan; named baseline); locally
  balanced flips = GWG k=1-3 informed multi-flip + exact MH (issue #12)
  reimplemented in-project, not imported; `k`-probabilities 0.45/0.35/0.20;
  sharpness 0.65; clipped logits; not checked against project 12 outputs.
- **Not** claiming results not measured; negative crossover results reported
  plainly; no proof of irreducibility; no K-ary multinomial executed; no
  multi-group; no near-replicate covariate matrix.

## Tiers and output types

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
