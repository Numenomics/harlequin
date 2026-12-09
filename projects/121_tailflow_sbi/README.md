# 121 · TailFlow-SBI: Heavy-Tailed Flow Matching + Self-Healing NPE/NLE + Local Calibration

Conditional rectified (continuous-time) flow matching for simulation-based inference with a **multivariate Student-$t_\nu$ source ($\nu > 4$)** instead of a Gaussian base, coupled with a **prior-free amortized likelihood-ratio head** $r_\omega(y,\theta)\approx p(y\mid\theta)/p(y)$, a **prior-shift / OOD self-healing bridge**, and **dataset-local calibration** (split-conformal order statistic $k=\lceil (n+1)(1-\alpha)\rceil$, conformalized quantile regression, `LC2ST`, sharpness at matched coverage).

Proof-of-concept for GitHub issue #19 (TailFlow-SBI). Verified on synthetic targets in a few minutes of CPU against independent ground truth (exact analytic identities, scipy, dense-quadrature posteriors, exact marginals, analytic control-variate results); baseline **`GaussianBaseFlow`** (identical conditional rectified flow matching, identical simulation / optimization / ODE budget, Gaussian source); ablation = heavy-tailed base on/off.

| | |
| :--- | :--- |
| Output | Conditional posterior samples $\theta\sim q_\psi(\theta\mid s_\phi(y))$ (`implicit_generator`); optional density components + `certified_audit` calibration |
| Exactness tier | `T4` Projection / Generalization + `T5` Frequentist / Finite-Sample Conformal Coverage (+ `T2` on the surrogate target under prior-shift refinement; per issue) |
| Status | PoC. **MEASURED** (see tables) |
| Source proposal | Numenomics/harlequin issue #19 |

## The idea

Standard amortized SBI uses Gaussian-source flows/diffusion trained on single-fidelity simulations; this project implements the issue's central mechanisms faithfully at PoC scale:

1. **Heavy-tailed Student-$t_\nu$ base flow matching.** Conditional rectified flow matching on
   $x_0\sim t_\nu(0,I_d)$, $x_1\sim p(\theta,y)$, context $c=s_\phi(y)$, $t\sim U[0,1]$,
   $x_t=(1-t)x_0 + t\,x_1$, velocity regression onto $u_t=x_1-x_0$; sampling integrates
   $dx/dt = v_\psi(x,t,c)$ from $x(0)\sim t_\nu$. Construction
   $x_0 = z/\sqrt{U/\nu}$, $z\sim N(0,I)$, $U\sim\chi^2_\nu$; marginals are scalar $t_\nu$;
   covariance $\frac{\nu}{\nu-2}I$; excess kurtosis $6/(\nu-4)$ for $\nu>4$. Constructor
   rejects $\nu\le 4$. **Gaussian base is the named baseline.**
2. **Shared summary encoder $s_\phi(y)$** (small MLP; not equivariant set/graph-IR) shared by
   posterior + ratio heads.
3. **Coupled NPE + NLE.** Posterior flow + **prior-free** amortized likelihood-ratio head:
   $\log r_\omega(y,\theta)=\logit\,D_\omega(\theta,s(y))$,
   $D_\omega = \sigma(\logit)=p_{\text{joint}}/(p_{\text{joint}}+p_{\text{prod}})$,
   $r_\omega(y,\theta)=p(y\mid\theta)/p(y)$. Trained on joint $( \theta,y )$ vs shuffled
   product-of-marginals; no prior input. (PoC trains the two heads; full joint shared-encoder
   training is simplified.)
4. **Self-healing bridge.** OOD diagnostics at $y_{\text{obs}}$: summary-space energy
   distance; variance of $\log r_\omega(y_{\text{obs}},\theta)$ under $\theta\sim q_\psi(\theta\mid y_{\text{obs}})$;
   combined trigger. **Local active sequential refinement** (TSNPE / BALD-lite):
   sample $\theta\sim q_\psi(\theta\mid y_{\text{obs}})$, simulate $y\sim p(y\mid\theta)$,
   fine-tune + replay strictly around $y_{\text{obs}}$; nothing else re-trains.
5. **Prior shift (zero retraining).** $p_{\text{new}}(\theta\mid y)\propto p_{\text{new}}(\theta)\,r_\omega(y,\theta)$
   [because $p(y\mid\theta)=p(y)\,r_\omega(y,\theta)$]; warm-started random-walk Metropolis
   (PoC realization of TCE) from $q_\psi(\theta\mid y_{\text{obs}})$; no re-amortization,
   no re-simulation, no likelihood calls. Shifted-prior accuracy checked against dense
   quadrature under $p_{\text{new}}$. An SIR variant (`prior_shift_reweight`) is included;
   it can break when proposal tail weights have unbounded variance.
6. **Multi-fidelity residual + control variate (groundwork).** Verified identity
   $\mathbb{E}[g_H] = \mathbb{E}[g_L] + \mathbb{E}[g_H-g_L]$; residual variance reduction
   $\operatorname{Var}(g_H-g_L)<\operatorname{Var}(g_H)$; two-level variance reduction;
   optimal allocation $n_{k,f}\propto p_k\,\sigma_{k,f}/\sqrt{c_{k,f}}$
   ("deployment mass × gradient SD / $\sqrt{\text{cost}}$"), checked against brute-force
   numerical optimization; budget checks. **Full multi-fidelity *training* of the flow and
   score-augmented (SCANDAL) supervision are not implemented** (see Scope).
7. **Dataset-local calibration.** Split-conformal $k$-th order statistic,
   $k=\lceil (n+1)(1-\alpha)\rceil$, $\hat q = s_{(k)}$ (or $+\infty$ if $k>n$);
   finite-sample marginal coverage $1-\alpha$ under exchangeability; empirical coverage checks;
   `shared.gates.gate_t5_frequentist_coverage`. Conformalized Quantile Regression intervals
   (calibration score $E_i=\max(\hat q_{lo}(y_i)-\theta_i,\theta_i-\hat q_{hi}(y_i))$;
   output $[\hat q_{lo}-Q,\hat q_{hi}+Q]$; verified empirical coverage + sharpness at matched
   $1-\alpha$, $\alpha=0.1$; $\alpha=0.05$ formula check for $k=\lceil(n+1)(1-\alpha)\rceil$).
   **LC2ST** (local classifier two-sample test at $y_{\text{obs}}$; held-out accuracy;
   chance 0.5; discrimination checks vs location / variance shifts calibrated to
   Bayes-optimal accuracy; LC2ST on flow vs quadrature truth at $y_{\text{obs}}$).

## Guarantees

| | |
| :--- | :--- |
| In theory | Conditional FM targets $v^*(x_t,t,c)=\mathbb{E}[x_1-x_0\mid x_t,t,c]$; perfect $v_\psi$ + exact ODE + $x_0\sim t_\nu$ recovers $q(\theta\mid y)$; source $t_\nu$ with $\nu>4$ has finite variance + kurtosis and *polynomial* tails, avoiding Gaussian-base exponential tail thinning; $r_\omega\to p(y\mid\theta)/p(y)$ at BCE optimum; prior shift target $p_{\text{new}}(\theta)\,r_\omega(y,\theta)$ exactly $p_{\text{new}}(\theta\mid y)$; split-conformal $k=\lceil(n+1)(1-\alpha)\rceil$ marginal coverage $\ge 1-\alpha$ under exchangeability; control-variate identity $\mathbb{E}[g_H]=\mathbb{E}[g_L]+\mathbb{E}[g_H-g_L]$; allocation optimum $n_{k,f}\propto p_k\sigma_{k,f}/\sqrt{c_{k,f}}$. |
| Where it can break | Split-conformal coverage is marginal over exchangeable deployment draws; breaks under unmodeled test-family shift; LC2ST is a diagnostic, not a proof; per-dataset local calibration here = marginal CQR + LC2ST at $y_{\text{obs}}$, not full amortized LC2ST-HPD + sharpness at matched coverage; on truly intractable + misspecified simulators exact $T2$ for the true simulator is impossible; OOD can trigger but cannot repair unmodeled likelihood; local refinement needs proposal coverage; MCMC prior shift relies on accuracy of $r_\omega$; heavy-tailed proposal reweighting (SIR variant) can blow up; Gaussian-base baseline can under-cover tails; PoC target is scalar + synthetic. |
| What the harness checks | Per-check PASS/FAIL; Student-$t_\nu$ marginals + covariance + tail exceedance + log-density vs scipy; $\nu>4$; rectified geometry; conditional FM target; shared encoder shapes; ratio-head prior-free shape; ratio accuracy vs analytic $\log p(y\mid\theta)-\log p(y)$ (marginal by quadrature); posterior W1 + extreme-quantile accuracy vs dense quadrature on held-in + held-out synthetic conditional targets; **central check: Student-$t_\nu$ base improves extreme-tail error vs Gaussian base** on identical budget; LC2ST chance + discrimination + calibration; conformal order statistic + brute force + empirical coverage + shared T5 gate; CQR coverage + sharpness; multi-fidelity identity + variance reduction + optimal allocation; OOD energy + log-ratio variance + trigger; local refinement improves under-served $y_{\text{obs}}$; prior shift zero retraining vs shifted-prior quadrature; simulation + velocity budgets; `CountedTarget` + `BudgetExceededError`. |

## Measured

Final harness run on a fresh Colab VM (JAX on CPU, `JAX_PLATFORMS=cpu`);
full output + baseline + PoC rows in `results.tsv`. Harness wall **108.4 s**;
**42 / 42 checks PASS**. Synthetic target `SyntheticTarget`
($\theta\sim N(0,1)$, $y=\theta+0.5\,t_4$ noise); train $n=4000$;
identical budgets for `TailFlow-SBI` (`ConditionalRectifiedFlow`, base
$t_{\nu=5}$) vs named baseline `GaussianBaseFlow` (Gaussian source); flow
matching $n_{\text{steps}}=3000$, batch 128, Adam lr $10^{-3}$; ODE 32
steps; posterior draws 2000; eval sweep 8 held-in + held-out observations;
dense-quadrature truth. Score = negative mean W1 (higher is better); tail
error = mean error at extreme posterior quantiles
$\{0.001, 0.01, 0.99, 0.999\}$.

### Baseline vs PoC (measured; per-check output in `results.tsv` / harness log)

| Metric | `GaussianBaseFlow` baseline | `TailFlow-SBI` ($t_\nu$ base) | Verdict |
| :--- | :--- | :--- | :--- |
| W1 held-in | **0.0778** | 0.0819 | baseline slightly lower |
| W1 held-out | **0.1245** | 0.1804 | baseline lower |
| Extreme-tail quantile error held-in | 0.2855 | **0.1736** | PoC lower (38 %) |
| Extreme-tail quantile error held-out | 0.3401 | **0.2648** | PoC lower (22 %) |
| results.tsv score held-in / held-out (=-W1) | -0.0778 / -0.1245 | -0.0819 / -0.1804 | see W1 rows |

**Central claim check:** `central_heavy_tail_base_improves_tails_held_in` /
`_held_out` PASS — on this synthetic heavy-tailed conditional target, the
Student-$t_\nu$ base has lower extreme-tail error than an identical
Gaussian-base flow at identical simulation + compute budgets. It does **not**
beat Gaussian base on overall W1; held-out overall W1 is worse. Source-side
tail checks (marginal $t_\nu$, exceedance at $c=3,5$, covariance, log-density
vs scipy) PASS; Gaussian thin tails are exactly what the claim says breaks
tail under-coverage.

### Other measured checks (all PASS)

- Conditional accuracy vs quadrature: held-in per-y W1
  {0.060, 0.046, 0.104, 0.117}; held-out {0.152, 0.159, 0.160, 0.251};
  accuracy + extreme-tail tolerances met; `shared.gates` projection
  generalization.
- Source $t_\nu$ $\nu=5$: KS max 0.0046; var 1.6671 vs 1.6667; off-diag
  0.0122; tail exceedance at 3,5 matches exact; log-density err $2\!\times\!10^{-15}$;
  `nu=4` rejected.
- Conditional FM: loss decreases (TailFlow 1.49→1.16; baseline 1.08→0.89);
  path + target checks.
- **NLE ratio head:** BCE decreases (1.37→1.08); **RMSE on log ratio
  0.1805** vs analytic $\log p(y\mid\theta)-\log p(y)$ (marginal $p(y)$ by
  quadrature); prior-free shape.
- **Split-conformal:** $k=\lceil (n+1)(1-\alpha)\rceil$ verified
  ($n=9,a=.1 k=9$; $n=19 k=18$; $n=99,a=.05 k=95$; $k=n+1\Rightarrow\infty$;
  brute force); empirical coverage **0.8967** vs target 0.9, $n_{cal}=500$,
  $k=451$, $\alpha=.1$; shared T5 gate.
- **CQR + sharpness at matched coverage:** empirical coverage **0.9000**
  target $1-\alpha=0.9$; sharpness **1.6654**; raw sharpness 1.5741;
  conformal inflation $Q=0.0456$; calibration + test $n=200+400$.
- **LC2ST:** chance 0.5033; location-shift 0.5944 (Bayes ~0.579); variance
  shift 0.6011 (Bayes ~0.580); at $y_{\text{obs}}$ accuracy **0.5667**
  (chance 0.5); held-out classifier; discrimination calibrated to
  Bayes-optimal accuracy, thresholds 0.54.
- **OOD:** summary energy in-dist 1.236 vs OOD 14.393 at $y=8$; log-ratio
  variance in-dist 0.5073 vs OOD 0.1558 (responds; *direction
  target-dependent*); combined trigger fires OOD only; OOD check uses
  misspecified / out-of-distribution observation.
- **Local refinement:** at under-served $y_{\text{obs}}=2.0$, W1
  **0.1946 → 0.1606** after one local round ($n_{extra}=500$, replay,
  no global retrain); $n_{sim}$ budget check.
- **Prior shift (zero retraining):** shifted $p_{new}=N(0.8,1)$; W1
  **0.3191 (unshifted) → 0.0149 (shifted)** vs dense-quadrature
  shifted-prior truth at $y=0.8$; acceptance rate 0.744; $n_{chains}=2000$;
  no re-amortization / re-simulation / re-training.
- **Multi-fidelity:** identity residual ~$10^{-16}$; corr 0.976;
  $\operatorname{Var}(g_H-g_L)=0.0498 < \operatorname{Var}(g_H)=1.0419$;
  two-level var 0.00060 < single 0.00208; allocation check output
  $n=[15.19, 20.25, 15.19]$; matches scipy numerical optimization; budget
  allocation formula.
- **Budgets:** $n_{sim}=4500$ vs cap 20000; velocity evals 384000 vs cap
  500000; `CountedTarget` max-evals + `BudgetExceededError`; `check_no_nans`.
- **Shared encoder:** shape + wiring; `nu > 4`.

### Measured negative findings (honest; not silently dropped)

- **Overall W1 did not uniformly improve** vs Gaussian base; Gaussian base
  was slightly / clearly lower on overall W1 (held-in slightly, held-out
  clearly); only extreme-tail error improved. The issue claims
  *tail under-coverage*, not overall W1; measured separately.
- **Log-ratio variance OOD direction is target-dependent;** at this target it
  *decreased* at extreme $y=8$ while other observations increased it. It is
  monitored + combined-with-energy, not assumed monotone.
- **One-round local refinement is not universal:** measured on extreme
  $y_{\text{obs}}=8.0$ in an earlier run, W1 *worsened* (1.59 → 2.88); one
  TSNPE-lite round cannot repair when current proposal cannot cover the
  shifted truth; check targets an under-served observation. Truly
  misspecified observations additionally cannot be fixed by local refinement
  if the model cannot generate them.
- **SIR prior shift can fail** on heavy-tailed proposal outputs (weight
  variance blow-up; measured); `prior_shift_mcmc` used instead.
- CQR conformal check is *marginal*, not conditional-at-$y_{\text{obs}}$;
  LC2ST at $y_{\text{obs}}$ reported accuracy ~0.57 (< perfect), not proof.
- All other "Scope of this PoC" simplifications below.

## Scope of this PoC

Skipped or simplified relative to issue #19, stated plainly:

1. **Multi-fidelity *training*.** We implement + verify the multi-fidelity
   residual control-variate *identity*, *variance reduction*, and *optimal
   allocation* rule; we do **not** train the velocity field with coupled
   low-fidelity residuals across strata/fidelities, nor run any
   $10\times$–$50\times$ simulation-reduction benchmark; no multi-fidelity
   simulator pairs. No score-augmented **SCANDAL** training when pathwise
   gradients exist.
2. **Equivariant set/graph-IR summary encoder.** `SummaryEncoder` is a plain
   MLP; equivariance + set/graph structure checked only for shape + wiring.
3. **TCE verbatim.** Prior shift uses warm-started random-walk Metropolis on
   $p_{\text{new}}(\theta)\,r_\omega(y_{\text{obs}},\theta)$; not an exact
   transport-correction (`TCE`) solver. Sampling-importance-resampling variant
   provided but shown weak on heavy-tailed proposals.
4. **Self-healing OOD.** Diagnostics + trigger + one local refinement round
   implemented; not BALD acquisition scoring; not TSNPE truncated-prior
   machinery; local refinement tested at an under-served observation; results
   at truly extreme / misspecified observations are measured + reported, not
   guaranteed. Misspecification beyond OOD-triggered local recalibration not
   repaired.
5. **Calibration.** Split-conformal + CQR marginal intervals + LC2ST at
   $y_{\text{obs}}$ tested; not full amortized LC2ST-HPD; not conformalized
   highest-density posterior credible regions at matched $90\%$/$95\%$
   coverage + sharpness + proper scores end-to-end; not dataset-local
   amortized conformal; not conditional (non-marginal) coverage.
6. **Intractable simulator suites.** Synthetic scalar conditional target with
   dense-quadrature truth; no collapsing-bound / leaky-competing-accumulator
   diffusions, Lotka–Volterra, SIR/SEIR; no BayesFlow / single-fidelity NPE
   comparison at identical total simulation + compute; no separate ablations
   for multi-fidelity, $r_\omega$, LC2ST, conformal on/off (only the
   heavy-tailed base ablation + Gaussian baseline).
7. **Dimensionality + conditioning.** 1D posterior accuracy test; multivariate
   Student-$t_\nu$ source verified separately; no graph/set observations;
   CQR tested in 1D; no SBC across $\theta$.
8. **Tractable-density output.** No CNF exact log-density head for the trained
   flow (source log-density checked; mechanism not density evaluation); no
   Polishability IS/MCMC polish of generated samples.

## Files

- `tailflow_sbi.py`: `ConditionalRectifiedFlow`, `GaussianBaseFlow`, Student-$t_\nu$
  source + log-density, conditional FM training, `SummaryEncoder`,
  `LikelihoodRatioHead`, `SyntheticTarget`, dense-quadrature posterior,
  split-conformal, CQR, LC2ST, OOD + local refinement, prior-shift MCMC/SIR,
  multi-fidelity control-variate checks. Mutable.
- `harness.py`: per-check verification harness; CLI `--status`, `--desc` /
  `--notes`, `--no-log`; appends baseline + PoC rows to `results.tsv`; shared
  budget/gate checks. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline + PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
