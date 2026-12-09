# 121: TailFlow-SBI — Heavy-Tailed Multi-Fidelity Flow Matching & Self-Healing NPE/NLE Bridge

You are researching **TailFlow-SBI** — simulation-based inference with a
conditional rectified (continuous-time) flow matching posterior
``q_psi(theta | s_phi(y))`` whose source distribution at ``t = 0`` is a
multivariate Student-t_nu base with ``nu > 4`` (matched to prior tail index)
instead of a Gaussian base, coupled with a **prior-free amortized
likelihood-ratio head** ``r_omega(y, theta) ~ p(y | theta) / p(y)``, a
**prior-shift / OOD self-healing bridge**, and **dataset-local calibration**
(split-conformal + LC2ST + sharpness at matched coverage).

Source proposal: GitHub issue #19
``[Proposal N1] Heavy-Tailed Multi-Fidelity Flow Matching & Self-Healing
NPE/NLE Bridge for Intractable SBI (TailFlow-SBI)``.

## Setup

- **Track**: Simulation-Based Inference (SBI); intractable / misspecified
  simulators; multi-fidelity; prior shift.
- **Representation**: `implicit_generator` (+ `tractable_density` components in
  the issue) with `certified_audit` calibration | output harness
  `harness_implicit_generator` style per-check verification; exactness
  **T4 Projection / Generalization + T5 Frequentist / Finite-Sample Conformal
  Coverage** (T2 on the surrogate target under prior-shift refinement; see
  issue). This PoC harness prints per-check PASS/FAIL, not a single score only.
- **Mutable file**: `tailflow_sbi.py`
- **Immutable files**: `harness.py`, `shared/*`
- **PoC synthetic targets** (few minutes CPU; independent ground truth):
  - `SyntheticTarget`: scalar conditional SBI, ``theta ~ N(0,1)``,
    ``y = theta + sigma * eps``, ``eps ~ t_{nu_lik}(0,1)``, ``nu_lik=4``,
    ``sigma=0.5``. Posterior ``p(theta | y_obs)`` and marginal ``p(y)`` by
    **dense quadrature**; shifted-prior posterior under ``p_new(theta)``
    (Gaussian mean shift ``mu_new=0.8``) by dense quadrature.
  - Source checks on multivariate Student-t_nu sampling vs scipy + exact
    marginal / tail / covariance identities; rectified-flow path geometry;
    conditional flow-matching targets; scalar log-density vs scipy.
  - Conformal checks on exchangeable synthetic scores with exact order
    statistic ``k = ceil((n + 1)(1 - alpha))``; conformalized quantile
    regression (CQR) on synthetic posterior intervals; LC2ST on calibrated
    vs shifted synthetic samples + LC2ST at ``y_obs``; multi-fidelity
    control-variate identity / variance reduction / optimal allocation vs
    analytic + numerical (scipy) results.
  - Conditional accuracy sweep at held-in and held-out ``y_obs`` values vs
    dense quadrature; baseline **`GaussianBaseFlow`** (identical conditional
    rectified flow matching, identical sims / optimization / ODE budget,
    Gaussian source instead of Student-t_nu); ablation target = heavy-tailed
    base on/off. Other ablations (multi-fidelity on/off, r_omega on/off,
    score-augmented SCANDAL on/off) are not run in this PoC.

## Mathematical core

1. **Heavy-tailed Student-t_nu base conditional rectified flow matching.**
   Source ``x0 ~ t_nu(0, I_d)`` (``nu > 4``; construction
   ``x0 = z / sqrt(U / nu)``, ``z ~ N(0,I)``, ``U ~ chi-square_nu``);
   target ``x1 ~ p(theta | y)``; context ``c = s_phi(y)``; ``t ~ U(0,1)``;
   interpolate ``x_t = (1 - t) x0 + t x1``; regress
   ``v_psi(x_t, t, c)`` onto ``u_t = x1 - x0`` with squared loss. Sample by
   Euler-integrating ``dx/dt = v_psi(x, t, c)``, ``x(0) ~ t_nu``, ``t: 0->1``.
2. **Shared summary encoder** ``s_phi(y)`` (small MLP in PoC; the issue asks
   for an equivariant set/graph-IR encoder) shared by NPE + NLE.
3. **Coupled NPE + NLE.** Joint training in the issue; PoC trains posterior
   flow and ratio head; ratio head trained on joint ``(theta, y)`` (label 1)
   vs shuffled product-of-marginals ``(theta, y')`` (label 0);
   ``log r_omega(y, theta) = logit D_omega(theta, s(y))``;
   ``r = p(y | theta) / p(y)``; **prior-free** (no prior input).
4. **Self-healing bridge.** OOD diagnostics at ``y_obs``: summary-space
   energy distance; variance of ``log r_omega(y_obs, theta)`` under
   ``theta ~ q_psi(theta | y_obs)``; trigger local refinement when OOD.
   **Local active sequential refinement** (TSNPE / BALD-lite PoC): sample
   ``theta ~ q_psi(theta | y_obs)``, simulate ``y ~ p(y | theta)``, fine-tune
   + replay strictly around ``y_obs`` rather than global retraining.
5. **Prior shift (zero retraining).** Shifted prior ``p_new(theta)``;
   target ``p_new(theta | y_obs) propto p_new(theta) r_omega(y_obs, theta)``;
   warm-started random-walk Metropolis (PoC realization of TCE) from
   ``q_psi(theta | y_obs)``; no re-amortization, no re-simulation.
   (An SIR variant `prior_shift_reweight` is provided; it can fail when
   proposal tails make importance-weight variance blow up.)
6. **Dataset-local calibration.** Split-conformal threshold on calibration
   score quantile ``k``-th order statistic,
   ``k = ceil((n + 1)(1 - alpha))``, ``qhat = s_(k)`` (or ``+inf`` if
   ``k > n``); marginal finite-sample coverage ``1 - alpha`` under
   exchangeability. Conformalized Quantile Regression intervals; LC2ST
   (held-out classifier two-sample test at ``y_obs``; chance accuracy 0.5);
   sharpness at matched coverage. ``alpha = 0.1`` (90%); checks accept
   ``alpha = 0.05`` (95%) formula verification.

## Metric & Gates

- **Primary PoC metric (higher is better)**: negative mean Wasserstein-1
  error vs dense-quadrature posterior on held-in + held-out synthetic
  conditional targets; tail-quantile error at extreme quantiles
  ``{0.001, 0.01, 0.99, 0.999}``; LC2ST accuracy; conformal coverage at
  matched sharpness; shifted-prior accuracy.
- **Hard checks** (each prints PASS/FAIL): analytic identities, quadrature
  accuracy, baseline comparison, calibration, budgets.
- **Budgets**: simulation budget ``n_sim <= MAX_SIMS_TOTAL``; velocity
  evaluation budget; `shared.gates` `CountedTarget` metering +
  `BudgetExceededError`; `gate_projection_generalization`;
  `gate_t5_frequentist_coverage`. Wall clock < 600 s.
- **Baseline**: `GaussianBaseFlow` named baseline; identical everything except
  Gaussian source; simple named baselines for LC2ST/conformal unit checks
  (chance 0.5; empirical coverage; analytic allocation; single-fidelity
  variance).

## Research directions (not implemented in this PoC; see README Scope)

- **Multi-fidelity training**: coupled low-fidelity residual
  ``E[g_H] = E[g_L] + E[g_H - g_L]`` across strata/fidelities; per
  ``(k,f)`` allocation ``n_{k,f} ∝ p_k sigma_{k,f} / sqrt(cost_{k,f})``;
  score-augmented SCANDAL training when pathwise gradients exist. The PoC
  verifies the identity / variance reduction / allocation rule analytically
  and numerically; it does not train a multi-fidelity flow.
- **Equivariant set/graph-IR summary encoder**; shared encoder checked for
  shape + wiring only.
- **Exact TCE** transport correction; PoC uses warm-started Metropolis.
- **Full intractable simulator suites** (collapsing-bound / leaky-competing
  accumulator diffusions, Lotka–Volterra, SIR/SEIR); PoC uses synthetic
  conditional targets with quadrature truth.
- **BayesFlow / single-fidelity NPE comparisons at identical total budget**;
  PoC baseline is Gaussian-base flow matching only.
- **Dataset-local LC2ST amortization + conformalized posterior HPD regions at
  matched 90% / 95% coverage + proper scores**; PoC tests LC2ST + CQR
  marginal intervals + conformal order statistic + LC2ST separately.
