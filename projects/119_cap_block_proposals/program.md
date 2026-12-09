# 119: Compositional Amortised block Proposals with exact correction and self-distillation (CAP)

You are prototyping the central mechanism of [Proposal F4](https://github.com/Numenomics/harlequin/issues/17):
amortise only the smallest irreducible 2–4D posterior factor, give it an exact
density head, and correct it by importance sampling so that the posterior draws
and evidence are exact regardless of network accuracy.  The same factor proposal
must compose to any number of persons without retraining.

## Setup
- **Track**: Track F — Factorised / Compositional Inference
- **Representation**: `tractable_density` feeding `weighted_particles` and `mcmc_stream`
- **Exactness tier**: `T0` (unbiased evidence) and `T2` (asymptotically exact draws), with an explicit uniform-ergodicity rate when the defensive prior mixture bounds the weights
- **Mutable file**: `cap_block_proposals.py`
- **Immutable file**: `harness.py`, `shared/*`
- **Synthetic suite** (all targets are 2-D person-level blocks; ground truth is analytic + 1-D quadrature, independent of the proposal):
  - Held-in: Gaussian person block with `n=12` trials, Gaussian hierarchical prior (training regime), composed at `N = 1, 8, 32` persons.
  - Held-out: prior-shifted block (`mu0=1.6, tau_mu=1.8, v0=-0.7, tau_v=0.8`) and a surrogate for DDM `rho = 0.5` misspecification (50% of trials drawn with 3× the assumed scale).
- **Named baseline**: full-covariance Laplace-Student-t (df 5) proposal fitted at the observed-data posterior mode using the exact Hessian.

## Metric & Gates
- **Score** (higher is better): `mean(-log(1+chi2))` over the held-in clean/composition cells and over the held-out shift/misspecification cells; the held-in score carries a small wall-time penalty.
- **Hard checks** (one PASS/FAIL line each in the harness):
  1. Exact-density head integrates to 1 under dense 2-D quadrature (`|log integral| <= 0.03`).
  2. Head sampler moments agree with the analytic mixture moments.
  3. `T0`: 96 replicate evidence estimates satisfy `gate_finite_unbiased` against quadrature log Z.
  4. `T2`: corrected draws satisfy `gate_asymptotic_exact` (`swd <= 0.35`, moment error `<= 0.20`); prior draws must fail that SWD tolerance.
  5. Same amortizer composes exactly at `N = 1, 8, 32` persons.
  6. Block Conditional SIR (i-SIR within Gibbs over persons, `K* = ceil(2(1+chi2))` per block) at `N = 8` passes the same `T2` gate.
  7. Defensive weight bound `log w <= log(L_max/lambda)`; i-SIR Doeblin constant `eps = (K-1)/(2 w_bar + K - 2)` with `w_bar = L_max/(lambda Z)` (Andrieu, Lee & Vihola 2018).
  8. Exactness preserved under prior shift and `rho=0.5`, with an increase in `chi2` and `K*` for the amortizer.
  9. Self-distillation of the method's own CSIR draws reduces held-out `chi2` after `n = 0..8` real datasets.
  10. Negative control: a perturbed log-density (surrogate for ODE integration error) biases log Z, while the exact head does not.
  11. Metered observed-data evaluations `<= 400,000`; wall clock `<= 480 s`.

## Research Directions
- **Factor-level amortization**: a 9-D context (data sufficient statistics, hyperparameters, factor-type one-hot) is mapped by a tiny MLP to a 3-component diagonal Student-t mixture with analytic `log_q` and exact reparameterised sampling.
- **Sampler-cost objective**: train on `log E_pi[pi / q_psi]`, estimated on exact draws from the simulated posterior; the defensive mixture is applied at inference time only, because including it in the training denominator moves the minimiser away from the target.
- **Exact correction and composition**: importance sampling and Block Conditional SIR with `q_def = (1-lambda) q_psi + lambda * prior`; independent per-block evidence estimates add and posterior draws concatenate, giving exactness for any `N`.
- **Bounded defensive weights**: `p(theta,y)/q_def <= L_max/lambda` with `L_max` computed analytically from the within-person residual sum of squares, giving an explicit per-dataset uniform-ergodicity rate.
- **Self-healing**: distil the CSIR posterior draws of real (shifted, misspecified) datasets back into `q_psi` and track the held-out sampler cost.
