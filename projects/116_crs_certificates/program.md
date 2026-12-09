# 116: Randomised certificates from O(1)-gap enclosures on cores and factorised blocks (CRS)

You are researching **CRS** — building an `$O(1)`-gap enclosure of the transport residual on a fixed partition of a low-dimensional core, then turning that enclosure into a finite-sample unbiased evidence estimate, a Hoeffding tail certificate, and exact rejection draws. The central mechanism is a cell-local exponential transport that removes the first-order residual, so the enclosure gap shrinks as `$O(h^2)$` and the randomised estimator attains the minimax-style rate `$n^{-s/d-1/2}$` with `$s=2$`.

## Setup

- **Track**: Track V — Certified Audits & Finite-Sample Guarantees
- **Representation**: Weighted Particles + Certified Audit (`harness_weighted_particles.py` + `harness_certified_audit.py` conventions | `T0` + `T1`)
- **Mutable file**: `crs_certificates.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Synthetic suites** (all analytic or dense-quadrature ground truth):
  - Held-in: collapsed Eight Schools core `(mu, log tau)` on a compact box holding >99.9% of the mass; analytic marginal density, 2D Gauss-Legendre ground truth.
  - Held-out: 3D Wiener/DDM block with a geometrically damped cosine series truncated at N=8 terms (rigorous remainder bound budgeted in the enclosure), dense 3D Gauss-Legendre ground truth of the full series.
  - Eligibility controls: smooth 2D quadratic core (`C* <= B`) and stiff 12D quadratic core (`C* > B`); `M_2` is read off each core's root-cell Hessian bound.
  - Rate suite: factorised quadratic cores at `d in {2,4,6}` with analytic normalisation.

## Metric & Gates

- **Primary metric** (higher is better): `-log(Z_hi/Z_lo) - relRMSE(Z_hat) - 0.01 * wall_sec`.
- **Hard gate** (all printed as PASS/FAIL per check):
  - C1: Eight Schools enclosure ratio `<= 1.5` in `<= 4096` cells; T1 containment (`Z_lo <= Z <= Z_hi`); zero enclosure violations on independent probes; T0 unbiasedness of `Z_hat / Z` across 12 seeds; Hoeffding 1% certificate from `10^4` draws (radius from the realised allocation); exact rejection draws match quadrature moments and the acceptance rate `Z/Z_hi` within 5 Monte Carlo SE; lower relative RMSE than unstratified uniform importance sampling at equal draws.
  - C2: 3D block enclosure sound against the full series (remainder budgeted); T1 containment; exact block draws match dense quadrature within 5 SE; block `Z_hat` relRMSE `<= 0.05`.
  - C3: eligibility admits the smooth core, refuses the stiff `d_c=12` core, and the closed-form `h*` (work ratio `2p/d_c`) is the minimiser on a dense grid.
  - C4: fitted log-log exponent of relRMSE versus total work at `d in {2,4,6}` equals `-(2/d + 1/2)` within 0.30.
  - Wall clock `<= 420 s`, zero NaNs.
- **Baseline**: plain unstratified uniform importance sampling from the same box at equal draws (reported with PSIS `k_hat`).

## Research Directions

- **Cell-local exponential transport**: `phi_k(u) ∝ exp(g_k.(u-m_k))` on each cell has analytic mass `Q_k = V_k/Vol(B)` in the mixture reference and an inverse-CDF draw. The log cell weight `log W_k(u) = log p~(u) - g_k.(u-m_k) + log C_k` has zero gradient at the cell midpoint.
- **Second-order Taylor enclosures**: `|log W_k(u) - log W_k(m_k)| <= 0.5 sum_ij sup|H_ij| rho_i rho_j`; the entrywise Hessian bounds come from interval arithmetic over each cell (round-to-nearest with a 1e-9 relative outward inflation), and the harness probes them independently.
- **Theorem B certificate**: width-proportional allocation `n_k ∝ b_k - a_k`, `sd(Z_hat) <= Delta/(2 sqrt(n))` and `Pr(|Z_hat - Z| >= t) <= 2 exp(-2 n t^2 / Delta^2)`.
- **Exact rejection draws**: accept `phi_k exp(r_hi_k)` proposals with probability `exp(r(u) - r_hi_k)`; accepted draws are i.i.d. from the target restricted to the box.
- **Zero-magic-number eligibility**: minimise `C*(h) = (R/h)^{d_c} c_cell + (M_p h^p/(2 p! eps))^2 c_eval` and admit only if `C* <= B`; the optimum satisfies enclosure-work/sampling-work `= 2p/d_c`.
