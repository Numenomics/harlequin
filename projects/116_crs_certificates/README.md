# 116 · Randomised certificates from O(1)-gap enclosures (CRS)

Bounding the transport residual to an `O(1)` gap on a fixed core partition, then stratified sampling with width-proportional allocation, gives a finite-sample unbiased evidence estimate with a Hoeffding tail certificate and exact rejection draws — without refining deterministically to `eps`.

| | |
| :--- | :--- |
| Output | Weighted particles + certified audit (`weighted_particles`, `certified_audit`) |
| Exactness tier | `T0` finite-sample unbiased + `T1` certified containment |
| Status | PoC — measured numbers below come from this project's harness runs |
| Score | `-log(Z_hi/Z_lo) - relRMSE(Z_hat) - 0.01 * wall_sec`. Higher is better |

## The idea

Work in transported coordinates on a compact core `B`. On each cell `A_k`, use a cell-local exponential reference `phi_k(u) ∝ exp(g_k.(u-m_k))` with `g_k = grad log p~(m_k)`. Its cell mass `C_k = prod_j 2 sinh(g_kj rho_kj)/g_kj` is analytic and its inverse-CDF sampler is closed-form. The residual `r(u) = log p~(u) + log Vol(B) - g_k.(u-m_k) + log C_k` has zero gradient at the cell midpoint, so a second-order Taylor model with an entrywise Hessian bound gives an `O(h^2)` enclosure `[r_lo_k, r_hi_k]` on every cell. The weights `Q_k exp(r)` then lie in `[a_k, b_k]` and `Delta = sum_k (b_k - a_k)` is the `O(1)` gap budget.

Stratified independent draws from `phi|_{A_k}` with `n_k ∝ b_k - a_k` give `sd(Z_hat) <= Delta/(2 sqrt(n))` and `Pr(|Z_hat - Z| >= t) <= 2 exp(-2 n t^2 / Delta^2)` (Popoviciu + Hoeffding). Rejection from `phi_k exp(r_hi_k)` accepts at rate `>= Z/Z_hi` and returns exact draws from the target restricted to `B`. The eligibility rule minimises `C*(h) = (R/h)^{d_c} c_cell + (M_p h^p/(2 p! eps))^2 c_eval` and refuses when `C* > B`; at the optimum enclosure work / sampling work `= 2p/d_c`.

## Guarantees

| | |
| :--- | :--- |
| In theory | `Z_lo <= Z <= Z_hi` for the box-truncated target if the per-cell Hessian bound is sound; `Z_hat` is unbiased for any allocation with `n_k >= 1`; the Hoeffding bound holds under width-proportional allocation; rejection draws are exact for the box-truncated target. |
| Where it can break | Cells still grow exponentially in core dimension when curvature is high; the enclosure relies on a conservative entrywise Hessian estimate (probed, not directed-rounding interval arithmetic); full unbounded tails are outside the PoC box; very small `Delta` needs many cells. |
| What the harness checks | Eight Schools collapsed core: ratio `<= 1.5` in `<= 4096` cells, T1 containment, zero unsound probe points, T0 across 12 seeds, 1% Hoeffding certificate at `1e4` draws, exact rejection-draw moments, and a uniform-IS baseline at equal draws. 3D Wiener block: series-remainder sound enclosure, T1 vs dense quadrature, exact block draws. Eligibility admit/refuse and `2p/d_c` work ratio. Minimax exponent at `d ∈ {2,4,6}`. |
| Measured | Held-in Eight Schools: `Z_hi/Z_lo = 1.340` in 316 cells (budget 4096), `Z in [2.211e-12, 2.963e-12]` vs `Z_true = 2.481e-12`, 0/64 unsound probe cells, 1% Hoeffding radius `0.00493 Z` from `1e4` draws (12/12 seeds inside), T0 `z_score = 0.000`, relRMSE `0.00020` vs uniform-IS `0.04498` (225x lower, baseline Pareto `k_hat = -0.722`). Held-out 3D Wiener block: enclosure `[13.297, 22.556]` contains quadrature `Z = 16.821`, 0 violations, acceptance `0.745` vs `Z/Z_hi = 0.746`, relRMSE `0.00025`. Eligibility: `C* = 16.2` admits, `C* = 77,550` refuses, work ratio `2.0000`. Minimax exponents `-1.233 / -0.876 / -0.832` at `d = 2/4/6` (theory `-1.500 / -1.000 / -0.833`). Full harness wall `21.16 s` (final run). |

## Scope of this PoC

- Implements the central mechanism: cell-local transport, `O(h^2)` Taylor enclosures, width-proportional stratified estimator, Hoeffding certificate, exact rejection draws, and the zero-magic-number cost rule.
- **Simplified**: the Eight Schools core is the analytic collapsed `(mu, log tau)` density truncated to `[-15,35] x [-6,4]`, which holds >99.9% of its mass. Ground truth is the same box integral by dense Gauss-Legendre quadrature; exterior tails are not enclosed.
- **Simplified**: the 3D Wiener/DDM block is a synthetic geometrically damped cosine series with a rigorous `rho^{N+1}/(1-rho)` truncation remainder, not the full hierarchical DDM likelihood. Its ground truth is dense 3D tensor quadrature.
- **Simplified**: Hessian envelopes use corner probes with a 50% cushion plus an additive margin, independently soundness-probed by the harness; this is not IEEE directed-rounding interval arithmetic.
- **Not implemented**: comparison against projects #51 and #60 at equal total wall time (only a named unstratified uniform-IS baseline with PSIS `k_hat` is run); adaptive non-box cells; the full exterior-tail budget; GPU execution.
- The minimax check measures what the mechanism actually delivers. At `d=4,6` the fitted exponents match `-(2/d+1/2)`; at `d=2` the measured exponent is `-1.233`, shallower than the theoretical `-1.5` over the tested grid sizes, so the rate claim holds only approximately in that case. The harness reports this rather than tuning it away.

## Files

- `crs_certificates.py`: cell-local exponential transport, Taylor enclosures, adaptive/uniform partitions, stratified estimator, Hoeffding certificate, rejection sampler, eligibility rule. Mutable.
- `harness.py`: independent quadrature ground truths, soundness probes, T0/T1 gates, baseline, per-check PASS/FAIL, and `results.tsv` logging. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
