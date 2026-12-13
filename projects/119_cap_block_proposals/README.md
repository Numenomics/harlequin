# 119 · CAP: Compositional Amortised Block Proposals with Exact Correction

Factor-level amortized Student-$t$ mixture proposals for person-level conditionals, paired with defensive importance weighting and Block Conditional SIR so one small network composes across group sizes without retraining.

Built for [Proposal F4](https://github.com/Numenomics/harlequin/issues/17): a small amortizer proposes each 2-D person-level conditional with an analytically normalized Student-$t$ mixture head, importance sampling produces unbiased evidence estimates and weighted particles, and i-SIR within Gibbs yields an MCMC stream with an explicit uniform-ergodicity rate under the defensive bound.

| | |
| :--- | :--- |
| Output | Normalized `q(theta)` (`tractable_density`) → `weighted_particles` + `mcmc_stream` |
| Exactness tier | `T0` unbiased evidence, `T2` asymptotically exact draws; explicit uniform-ergodicity rate under the defensive bound |
| Status | PoC. All 13 gated checks pass. Held-in score -0.2234 (baseline -0.2135), held-out -1.4743 (baseline -0.2276); see measured numbers below |
| Score | Mean `(-log(1+chi2))` over held-in clean/composition cells and held-out shift/misspecification cells; higher is better |

## The idea

A monolithic amortizer for the full joint posterior carries uncorrected
approximation bias and must be retrained when the group size or downstream
structure changes. CAP instead learns only the irreducible factor conditional
`q_psi(theta_block | data_block, phi)`, keyed by factor type. Because the block
is 2-D, the network is tiny and the density head is exact:

1. **Exact-density head**: a K=3 diagonal Student-t mixture (df 5). It has a
   closed-form normalised `log_q` and exact sampling; no ODE integration error
   enters the importance weights.
2. **Sampler-cost training**: fit `q_psi` by minimising `log E_pi[pi / q_psi]`
   on exact draws from simulated posteriors. The defensive prior mixture is
   applied at inference time, not in the training denominator, so the minimiser
   remains the target.
3. **Exact correction and composition**: sample `q_def = (1-lambda) q_psi +
   lambda * prior`, weight by `p/q_def`, and resample. Per-block log evidences
   add and per-block draws concatenate, so one amortizer serves `N = 1, 8, 32`
   persons unchanged.
4. **Block Conditional SIR**: each block keeps its current state as particle 0,
   draws `K-1` fresh particles from `q_def`, and moves to particle `j` with
   probability proportional to `p/q_def`. This i-SIR kernel leaves the posterior
   invariant for any `q_def`. Blocks are conditionally independent given `phi`,
   so a Gibbs sweep is one i-SIR update per block. `K* = ceil(2(1+chi2))` is set
   per block from a pilot SIR estimate of `chi2`.
5. **Bounded weights and explicit rate**: `w = p/q_def <= L_max/lambda` with an
   analytic `L_max`, so `sup pi/q_def <= w_bar = L_max/(lambda Z)`. Then i-SIR
   satisfies `P(theta, .) >= eps pi(.)` with `eps = (K-1)/(2 w_bar + K - 2)`
   (Andrieu, Lee & Vihola 2018), hence `||P^n - pi||_TV <= (1-eps)^n`.
6. **Self-distillation and cost law**: the CSIR draws of each real (misspecified)
   dataset are distilled back into `q_psi`; `chi2` rises under OOD data and
   `K*` grows with it.

## Guarantees

| | |
| :--- | :--- |
| In theory | Weighted draws from an exactly normalised proposal give `E[Z_hat] = Z` and consistent weighted particles for any proposal; i-SIR leaves the posterior invariant for any proposal and is uniformly ergodic with constant `eps = (K-1)/(2 w_bar + K - 2)` when the defensive mixture bounds the weights. Composition is exact because blocks are conditionally independent given the hyperparameters. |
| Where it can break | `L_max` grows quickly with trials per block, so the explicit rate is very slow (`eps ~ 6e-3` here) even when the chain mixes well in practice; the amortizer's benefit disappears for one-off datasets; a Student-t mixture head cannot represent strongly multimodal blocks well. Our `rho=0.5` condition is a variance-inflation surrogate, not a real DDM misspecification. |
| What the harness checks | Density normalisation by 2-D quadrature; sampler/density moment agreement; `T0` gate on 96 replicate evidence estimates; `T2` gate (SWD and moments) against independent quadrature/inverse-CDF draws, plus a check that prior draws fail that SWD tolerance; exactness at `N=1,8,32` with one amortizer; Block Conditional SIR chain at `N=8` against the joint reference; the analytic `L_max/lambda` weight bound and i-SIR constant; exactness plus cost increase under prior shift and `rho=0.5`; self-distillation curve on the method's own CSIR draws; an ODE-error negative control; metered evaluation budget and wall cap. |
| Measured | Colab CPU run after the review fixes (68.76 s, 93,369 metered evals; Laplace-t baseline run 61.40 s, all gated checks pass): `chi2` 0.167 on the clean block vs 0.221 for the Laplace-t baseline; `T0` z-score 0.72; `T2` SWD 0.0212, moment error 0.0095 (prior draws: SWD 0.936). One amortizer at `N=1/8/32`: SWD 0.0168/0.0190/0.0221, mean `chi2` 0.177/0.389/0.281. Block CSIR at `N=8`: `K*` 3–5, move rate 0.609, SWD 0.0218, moment error 0.0127. Defensive bound `max log w = -23.83 <= -19.22`; `w_bar <= 172.2`, i-SIR `eps = 5.79e-3` at `K*=3`. Prior shift: `chi2` 2.024 (`K*` 7 vs 3); `rho=0.5` surrogate: `chi2` 5.310 (`K*` 13 vs 3), both still `T2`-exact. Self-distillation: `chi2` 0.910 → 0.475 over 8 real datasets (best 0.286 after one; not monotone). ODE-error control: `|log Z error|` 0.0043 exact vs 0.1185 with the perturbed log-density. |

### What the measurements say about the claim

The exactness claims held up: evidence was unbiased to 0.72 SE, weighted
particles and the CSIR chain both matched independent quadrature references at
every dataset size, and the defensive bound held. The proven i-SIR constant is
very small (`eps = 5.8e-3`), so the explicit per-dataset rate is a weak
guarantee; the observed move rate of 0.61 shows the chain mixes far faster than
that bound. The amortized proposal had lower sampler cost than the named
Laplace-t baseline on the clean training-regime block (0.167 vs 0.221), but not
on average over the composition cells, where `N=8` reached `chi2` 0.389, so the
held-in score is below the baseline's. Out of distribution it is clearly
worse: prior shift and the `rho=0.5` surrogate raised `chi2` to 2.02 and 5.31
(baseline 0.292 and 0.220), so the raw held-out score is far below the
baseline (-1.474 vs -0.2276). Correctness was preserved, and `K*` rose
automatically, but the amortization win was not: self-distillation on the
method's own CSIR draws cut the held-out `chi2` from 0.91 to 0.29–0.54. "Correctness never
depends on network accuracy" is supported; "amortized speed across arbitrary
dataset sizes" is not supported out of distribution in this toy.

## Scope of this PoC

- The irreducible factor is a synthetic Gaussian person block `(mu, log sigma)`
  with `n=12` trials, not a DDM. The `rho=0.5` condition is a 50% variance
  inflation surrogate, not a DDM contamination parameter.
- Ground truth is analytic marginalisation over `mu` plus 1-D inverse-CDF
  quadrature over `log sigma`. The amortizer is also trained on these quadrature
  draws; this replaces ancestral sampling from the IR for training data.
- The hierarchical hyperparameters `phi` are fixed per dataset (no outer
  Gibbs/SIR update of `phi`); Block Conditional SIR runs over persons given `phi`.
- `K* = ceil(2(1+chi2))` is a rule of thumb (about two effective particles per
  i-SIR step), not the issue's cost-law optimum; there is no tempering `T`.
- One factor type is trained; the second (OOD) type is reached by prior shift /
  distillation rather than a separate trained key.
- The negative control perturbs the log-density by a known smooth error instead
  of integrating a neural ODE; it tests the density-error claim, not ODE solvers.
- No DDM grid, no `sbibm`/C2ST, no BayesFlow latency comparison, and no
  $\hat Z$-based model comparison; these need simulator targets and larger runs.

## Files

- `cap_block_proposals.py`: exact Student-t mixture head, defensive mixture,
  sampler-cost training, self-distillation, IS/SIR correction, Block Conditional
  SIR (i-SIR) with its Doeblin constant, and composition. Mutable.
- `harness.py`: per-check PASS/FAIL verification against analytic quadrature
  ground truth, named Laplace-t baseline, budget gates and `results.tsv` logging. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from real harness runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
