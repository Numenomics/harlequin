# 119 · CAP: Compositional Amortised Block Proposals with Exact Correction

A proof of concept for [Proposal F4](https://github.com/Numenomics/harlequin/issues/17).
A tiny factor-level amortizer proposes the 2-D person-level conditional; an
analytically normalised Student-t mixture head makes its density exact; Block
Conditional SIR corrects it to exact posterior draws and unbiased evidence, and
the same amortizer composes to any number of persons without retraining.

| | |
| :--- | :--- |
| Output | Normalized `q(theta)` (`tractable_density`) → `weighted_particles` + `mcmc_stream` |
| Exactness tier | `T0` unbiased evidence, `T2` asymptotically exact draws; explicit uniform-ergodicity rate under the defensive bound |
| Status | PoC. All 12 checks pass. Held-in score -0.2052 (baseline -0.2082), held-out -1.2539 (baseline -0.2222); see measured numbers below |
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
4. **Bounded weights and explicit rate**: `w = p/q_def <= L_max/lambda` with an
   analytic `L_max`; the resulting independence-MH kernel has
   `||P^n - pi||_TV <= (1-eps)^n`, `eps = lambda Z / L_max`.
5. **Self-distillation and cost law**: exact draws from real (shifted or
   misspecified) datasets are distilled back into `q_psi`; `chi2` rises under
   OOD data and `K* = ceil(2(1+chi2))` reports the automatic extra SIR cost.

## Guarantees

| | |
| :--- | :--- |
| In theory | Weighted draws from an exactly normalised proposal are exact for any proposal; `E[Z_hat] = Z` and the defensive mixture bounds weights by `L_max/lambda`, giving uniform ergodicity with rate `1 - lambda Z/L_max`. Composition is exact because blocks are conditionally independent given the hyperparameters. |
| Where it can break | `L_max` grows quickly with trials per block, so the explicit rate can be very slow; the amortizer's benefit disappears for one-off datasets; a Student-t mixture head cannot represent strongly multimodal blocks well. Our `rho=0.5` condition is a variance-inflation surrogate, not a real DDM misspecification. |
| What the harness checks | Density normalisation by 2-D quadrature; sampler/density moment agreement; `T0` gate on 96 replicate evidence estimates; `T2` gate (SWD and moments) against independent quadrature/inverse-CDF draws; exactness at `N=1,8,32` with one amortizer; the analytic `L_max/lambda` weight bound and rate; exactness plus cost increase under prior shift and `rho=0.5`; self-distillation curve; an ODE-error negative control; metered evaluation budget and wall cap. |
| Measured | Colab CPU run (60.39 s, 54,369 metered evals): `chi2` 0.187 on the clean block vs 0.225 for the Laplace-t baseline; `T0` z-score 0.72; `T2` SWD 0.0285, moment error 0.0108. One amortizer at `N=1/8/32`: SWD 0.0242/0.0231/0.0226, `chi2` 0.201/0.241/0.285. Defensive bound `max log w = -17.73 <= -13.27`, `eps = 5.93e-3`, `rho = 0.994069`. Prior shift: `chi2` 1.335 (`K*` 5 vs 3); `rho=0.5` surrogate: `chi2` 4.258 (`K*` 11 vs 3), both still `T2`-exact. Self-distillation: `chi2` 4.215 → 0.491 over 8 real datasets. ODE-error control: `|log Z error|` 0.0056 exact vs 0.0549 with the perturbed log-density. |

### What the measurements say about the claim

The exactness claims held up: evidence was unbiased to 0.72 SE, draws matched
independent quadrature references at every dataset size, and the defensive
bound and explicit rate were satisfied. The amortized proposal had lower
sampler cost than the named Laplace-t baseline on the training distribution
(0.187 vs 0.225), but **not** out of distribution: prior shift and the `rho=0.5`
surrogate raised `chi2` to 1.34 and 4.26, so the raw held-out score was worse
than the baseline (-1.254 vs -0.222). Correctness was preserved, but the
amortization win was not: only after self-distillation on 8 real datasets did
the held-out `chi2` fall back to 0.49. The "correctness never depends on
network accuracy" part of the claim is supported; "amortized speed across
arbitrary dataset sizes" is only supported after adaptation in this toy.

## Scope of this PoC

- The irreducible factor is a synthetic Gaussian person block `(mu, log sigma)`
  with `n=12` trials, not a DDM. The `rho=0.5` condition is a 50% variance
  inflation surrogate, not a DDM contamination parameter.
- Ground truth is analytic marginalisation over `mu` plus 1-D inverse-CDF
  quadrature over `log sigma`; this replaces ancestral sampling from an
  importance sampler / IR for training data.
- The hierarchical hyperparameters `phi` are fixed per dataset (no outer
  Gibbs/SIR over `phi`); composition is over persons given `phi`.
- One factor type is trained; the second (OOD) type is reached by prior shift /
  distillation rather than a separate trained key.
- The negative control perturbs the log-density by a known smooth error instead
  of integrating a neural ODE; it tests the density-error claim, not ODE solvers.
- No DDM grid, no `sbibm`/C2ST, no BayesFlow latency comparison, and no
  $\hat Z$-based model comparison; these need simulator targets and larger runs.

## Files

- `cap_block_proposals.py`: exact Student-t mixture head, defensive mixture,
  sampler-cost training, self-distillation, Block Conditional SIR and composition. Mutable.
- `harness.py`: per-check PASS/FAIL verification against analytic quadrature
  ground truth, named Laplace-t baseline, budget gates and `results.tsv` logging. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC rows from real harness runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
