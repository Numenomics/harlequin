# 111: Marginalizing Person-Level Wiener Drift Analytically in Hierarchical Latent-Trait Regression

You are researching **analytic Wiener drift collapse** for hierarchical drift-diffusion models (DDMs) — exploiting the Girsanov decomposition of the first-passage likelihood into an exact quadratic drift tilt plus a drift-independent zero-drift series, so that the person-level drift integral becomes a closed-form Gaussian and the zero-drift series is cached once per trial.

## Setup
- **Track**: Track A — Latent-Trait & Hierarchical Regression (Rollout: Wave 4)
- **Representation**: Functional (`harness_functional.py` | `T0` Finite-Sample Unbiased for the analytic drift integral)
- **Mutable file**: `wiener_drift_collapse.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Suites**:
  - Held-in: additive-drift collapse scenarios (both response signs, nonzero $\beta_1$, uneven RTs, near-wall $t_0$, large $\tau_1$ and small $\sigma$)
  - Held-out: exponential-drift ($d = e^{\alpha_1+u}$) cached-series quadrature and a hierarchical regression-slope ($\beta_1$) posterior benchmark

## Metric & Gates
- **Primary Metric** (higher is better): $-\max_c(\text{err}_c/\text{tol}_c) - 0.01\log_{10}(1+\text{series\_calls})$ over the split's checks (held-in: collapse and restoration; held-out: exponential drift and $\beta_1$). Series calls are counted where the series is evaluated.
- **Hard Gate**:
  - Zero-drift series parity against independent method-of-images and eigenfunction series (`max |diff| <= 1e-7`)
  - The drifted trial density reproduces the closed-form first-passage Laplace transform $E[e^{-s\tau};\text{boundary}]$ (derived from the backward ODE, not from Girsanov) for both boundaries, several drifts and $s$ (`max err <= 1e-6`)
  - Exact additive collapse matches brute-force quadrature over $u$ of the product of per-trial densities (`max |log marginal err| <= 1e-9`)
  - Conditional restoration $u \mid \text{data} \sim \mathcal N(h/Q, 1/Q)$ matches quadrature moments (`max err <= 1e-8`)
  - Exponential-drift cached-$f_0$ quadrature matches a fine reference (`<= 1e-6`) with zero extra Wiener series calls
  - Hierarchical $\beta_1$ posterior matches direct 401-node quadrature (`max |\Delta \log p| <= 5e-3`, 95% interval width within $5\times10^{-2}$)
  - PoC series calls $\le 6000$, wall-clock time $\le 240$ s
- **Baseline**: direct 1D quadrature over $u$ that recomputes the Wiener first-passage series at every quadrature node and every $\beta_1$ grid point.

## Research Directions
- **Girsanov Drift Split**: Write each trial's log density as $\log f_0(T;a) + A_{\text{trial}} d - T d^2/2$ with $A_{\text{trial}} = (a/2)(2\,\text{dec}-1)$, $T = rt - t_0$, so the zero-drift series $f_0$ is completely independent of drift and response sign.
- **Exact Gaussian Collapse & Restoration**: With $u \sim \mathcal N(0,\tau_1^2)$, additive drift $d=\alpha_1+u$ and Gaussian trait regression, the integrand is $\exp(hu - Qu^2/2)$ with $Q = \tau_1^{-2} + T + \beta_1^2/\sigma^2$ and $h = A - T\alpha_1 + \beta_1 e_i/\sigma^2$, hence $\int f\,du = f(0)\sqrt{2\pi/Q}\,e^{h^2/(2Q)}$ and $u \mid \text{data} \sim \mathcal N(h/Q, 1/Q)$.
- **Cached-Series Exponential Drift**: For $d = e^{\alpha_1+u}$ the drift enters nonlinearly, but $f_0$ stays cached at fixed $(a, t_0)$, so the remaining 1D integral over $u$ costs no extra Wiener series evaluations.
- **Table of Applicable Variants**: Record which DDM variants keep the identity exact (additive linear drift, fixed bias $w=1/2$ or known-bias tilt), which need 1D quadrature (exponential drift), and which leave the PoC (leak/urgency/collapsing bounds, the Stage-2 Girsanov–Poisson path estimator).
