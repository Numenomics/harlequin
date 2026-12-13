# 116 · Randomised certificates from O(1)-gap enclosures (CRS)

Bounding the transport residual to an `O(1)` gap on a fixed core partition, then stratified sampling with width-proportional allocation, gives a finite-sample unbiased evidence estimate with a Hoeffding tail certificate and exact rejection draws — without refining deterministically to `eps`.

| | |
| :--- | :--- |
| Output | Weighted particles + certified audit (`weighted_particles`, `certified_audit`) |
| Exactness tier | `T0` finite-sample unbiased + `T1` certified containment |
| Status | PoC. **Gate fails** on one check: the fitted minimax exponent at `d=6` is `-0.529` vs theory `-0.833` (tolerance 0.30). All other 16 checks pass. |
| Score | `-log(Z_hi/Z_lo) - relRMSE(Z_hat) - 0.01 * wall_sec`. Higher is better |

## The idea

Work on a compact core `B`. On each cell `A_k` (midpoint `m_k`, half-widths `rho_k`, volume `V_k`) use a cell-local exponential reference `phi_k(u) ∝ exp(g_k.(u-m_k))` with `g_k = grad log p~(m_k)`. Its normaliser `C_k = prod_j 2 sinh(g_kj rho_kj)/g_kj` is analytic, its inverse-CDF sampler is closed-form, and the mixture `sum_k (V_k/Vol B) phi_k` is a normalised reference with analytic cell masses. The cell weight `W_k(u) = p~(u)/phi_k(u)` is unbiased for the cell integral, and `log W_k` has zero gradient at `m_k`. Taylor's theorem with an interval bound on the Hessian over the whole cell gives an `O(h^2)` enclosure, so `W_k(u)` lies in `[a_k, b_k]` and `Delta = sum_k (b_k - a_k)` is the `O(1)` gap budget.

Stratified independent draws with `n_k ∝ b_k - a_k` give `sd(Z_hat) <= Delta/(2 sqrt(n))` and `Pr(|Z_hat - Z| >= t) <= 2 exp(-2 n t^2 / Delta^2)` (Popoviciu + Hoeffding). The code uses the same bound with the realised integer allocation, `sum_k (b_k-a_k)^2/n_k`, so the rounding to `n_k >= 1` cannot break it. Rejection from the envelope `sum_k b_k phi_k` accepts at rate `Z/Z_hi` and returns exact draws from the target restricted to `B`. The eligibility rule minimises `C*(h) = (R/h)^{d_c} c_cell + (M_p h^p/(2 p! eps))^2 c_eval` in closed form, with `M_2` read off the core's root-cell Hessian bound, and refuses when `C* > B`; at the optimum enclosure work / sampling work `= 2p/d_c`.

## Guarantees

| | |
| :--- | :--- |
| In theory | `Z_lo <= Z <= Z_hi` for the box-truncated target. The per-cell Hessian bounds come from interval arithmetic over each cell (Eight Schools: closed-form Hessian entries; Wiener block: interval cos/sin through the series and its derivatives). For the Wiener block the `N=8` series remainder `|S - S_N| <= 0.2^8/0.8` enters the enclosure as `-log(1 - T/F_lo)` per cell. `Z_hat` is unbiased for any allocation with `n_k >= 1`; the Hoeffding bound holds for the realised allocation; rejection draws are exact for the box-truncated target. |
| Where it can break | The interval arithmetic uses round-to-nearest floats with a 1e-9 relative outward inflation, not directed rounding, so the bounds are rigorous only up to that rounding margin. Interval dependency makes the bounds loose on wide cells (more cells needed). Cells grow exponentially in core dimension. Full unbounded tails are outside the PoC box. Wiener rejection draws and `Z_hat` are exact for the `N=8` truncated block, which differs from the full series by at most `8.4e-6` in log density. |
| What the harness checks | Eight Schools collapsed core: ratio `<= 1.5` in `<= 4096` cells, T1 containment, zero violations when 256 cells are probed with the harness's own density, T0 on `Z_hat/Z` across 12 seeds, the 1% Hoeffding certificate at `1e4` draws, rejection-draw moments and acceptance rate within 5 Monte Carlo SE, and a uniform-IS baseline at equal draws. 3D Wiener block: enclosure probed against the full 16-term series, T1 vs dense quadrature, exact block draws within 5 SE, `Z_hat` accuracy. Eligibility admit/refuse and a dense-grid check that the closed-form `h*` is the minimiser. Minimax exponent at `d ∈ {2,4,6}`. |
| Measured | Colab CPU run after the review fixes (17.17 s). Held-in Eight Schools: `Z_hi/Z_lo = 1.232` in 1066 cells (budget 4096), `Z in [2.271e-12, 2.798e-12]` vs `Z_true = 2.481e-12`, 0 probe violations; T0 z-score `0.33` on the relative scale; 1% Hoeffding radius `0.00356 Z` from `1e4` draws (12/12 seeds inside); relRMSE `0.00013` vs uniform-IS `0.03932` (baseline `k_hat = -0.766`; CRS also spent 1066 gradient evaluations on the partition); rejection acceptance `0.8844` vs `Z/Z_hi = 0.8866`. Held-out 3D Wiener block: enclosure `[12.543, 24.218]` contains quadrature `Z = 16.821` (ratio 1.931), 0 violations against the full series, acceptance `0.6906` vs `0.6946`, relRMSE `0.00022`. Eligibility: `C* = 25.6` admits (`M_2 = 2`), `C* = 72,944` refuses (`M_2 = 48`), work ratio `2.0000`. Minimax exponents `-1.631 / -1.026 / -0.529` at `d = 2/4/6` (theory `-1.500 / -1.000 / -0.833`): **`d=6` fails**. Scores `-0.2512` held-in / `-0.6708` held-out; the uniform-IS baseline scores `-0.0364 / -0.0155` because its score has no enclosure term. |

### What the measurements say

The certificate machinery holds up with rigorous bounds. The interval Hessians need more cells than the earlier corner-probe heuristic (1066 vs 316) but still reach a ratio of 1.23 within budget, and the T1, probe, T0 and Hoeffding checks pass. The T0 check now tests something: the earlier run gated absolute `Z_hat` at `Z ~ 1e-12`, where the shared gate's `se < 1e-15` fallback passes any estimate. The randomised rate claim is only partly supported. `d=2` and `d=4` match theory, but at `d=6` the fitted exponent is `-0.53`. Over the tested grid (`k = 4,5,6` cells per axis, 16 seeds) the relRMSE values are near `3e-5` and noisy, so that exponent is poorly determined. The earlier pass at `d=6` (`-0.832`) came from the same noisy design.

## Scope of this PoC

- Implements the central mechanism: cell-local transport, `O(h^2)` Taylor enclosures with interval Hessian bounds, a rigorous series-remainder budget, the width-proportional stratified estimator, the Hoeffding certificate, exact rejection draws, and the zero-magic-number cost rule.
- **Simplified**: the Eight Schools core is the analytic collapsed `(mu, log tau)` density truncated to `[-15,35] x [-6,4]`, which holds >99.9% of its mass. Ground truth is the same box integral by dense Gauss-Legendre quadrature; exterior tails are not enclosed.
- **Simplified**: the 3D Wiener/DDM block is a synthetic geometrically damped cosine series, not the full hierarchical DDM likelihood. Its ground truth is dense 3D tensor quadrature of the 16-term series.
- **Simplified**: the eligibility controls are quadratic cores (smooth 2D, stiff 12D) with exact Hessian bounds; the budget `B = 100` and `eps = 0.01` are inputs.
- **Not implemented**: comparison against projects #51 and #60 at equal total wall time (only a named unstratified uniform-IS baseline with PSIS `k_hat` is run); Theorem A cell-local method selection; radial-shell cells; the exterior-tail budget; directed-rounding interval arithmetic; GPU execution.

## Files

- `crs_certificates.py`: interval arithmetic, cell-local exponential transport, Taylor enclosures, series remainder, adaptive/uniform partitions, stratified estimator with Hoeffding certificate, rejection sampler, closed-form eligibility rule. Mutable.
- `harness.py`: independent densities and quadrature ground truths, soundness probes, T0/T1 gates, baseline, per-check PASS/FAIL, and `results.tsv` logging. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
