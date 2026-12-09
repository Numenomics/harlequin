# 121: TailFlow-SBI — Heavy-Tailed Multi-Fidelity Flow Matching & Self-Healing NPE/NLE Bridge

You are researching **TailFlow-SBI**: simulation-based inference with a
conditional rectified flow-matching posterior ``q(theta | y)`` whose source is a
Student-t_nu base (``nu > 4``, matched to the prior's tail index) instead of a
Gaussian, trained with multi-fidelity control variates, coupled to a prior-free
likelihood-ratio head ``r(y, theta) ~ p(y | theta) / p(y)``, and wrapped in a
self-healing bridge (OOD triggers, truncated sequential refinement, zero-retraining
prior shift) with split-conformal calibration.

Source proposal: GitHub issue #19.

## Setup

- **Track**: simulation-based inference; heavy tails, multi-fidelity, prior shift.
- **Representation**: `implicit_generator` (with a per-draw change-of-variables log density)
  + `certified_audit` calibration; exactness T4 + T5.
- **Mutable file**: `tailflow_sbi.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Target**: ``theta ~ t_5(0, 1)``, ``y = theta + 0.5 eps``, ``eps ~ t_4``. Both
  factors are Student-t, so the posterior has polynomial tails. Ground truth is
  a dense-quadrature posterior (exact quantiles). The low-fidelity simulator
  replaces ``eps`` by its Gaussian core (same draw, coupled).

## Mechanisms

1. **Student-t base flow matching.** ``x0 ~ t_nu``, ``x_t = (1-t) x0 + t x1``,
   regress ``v(x_t, t, y)`` onto ``x1 - x0``; Euler sampling with the exact
   log-determinant of each Euler step, so every draw has a change-of-variables log q (exact only if each step is injective).
2. **Multi-fidelity control variate.** Loss ``L_lo(low pool) + [L_hi - L_lo](coupled pairs)``;
   its gradient is unbiased for the high-fidelity objective.
3. **Likelihood-ratio head** (classifier on joint vs shuffled pairs), used for
   prior shift (Metropolis on ``p_new(theta) r(y_obs, theta)`` warm-started from q)
   and for the NPE/NLE consistency diagnostic
   ``Var_q[log p(theta) + log r(y, theta) - log q(theta | y)]``.
4. **TSNPE refinement.** New simulations from the prior truncated to a wide
   region of ``q(theta | y_obs)``, mixed with prior replay; unbiased at ``y_obs``
   as long as the region covers the posterior.
5. **Calibration.** Split-conformal order statistic ``k = ceil((n+1)(1-alpha))``,
   CQR intervals, classifier two-sample test.

## Metric & Gates

- **Score** (higher is better): ``-mean W1`` to the quadrature posterior over
  held-in and held-out observations, averaged over 3 training seeds.
- **Checks**: sampler/log-density vs scipy; flow log q vs a histogram of its own
  draws; W1 and extreme-quantile error vs quadrature; Student-t vs Gaussian base
  on extreme-quantile error; multi-fidelity vs single-fidelity at 400 high-fidelity
  simulations; ratio head vs analytic log ratio; OOD triggers with thresholds
  calibrated on in-distribution observations; TSNPE truncation safety and
  improvement; prior-shift accuracy; conformal and CQR coverage; wall clock < 600 s.
- **Baseline**: `GaussianBaseFlow`, identical except for the source.

## Research directions (not implemented; see README Scope)

- Learned equivariant set/graph summary encoder shared by both heads.
- Score-augmented (SCANDAL) training; stratified fidelity allocation.
- Exact TCE transport in place of random-walk Metropolis.
- Intractable simulator suites (accumulator diffusions, Lotka–Volterra,
  SIR/SEIR) and BayesFlow / NPE comparisons.
- Amortized LC2ST and conformal HPD regions at matched 90% / 95% coverage.
