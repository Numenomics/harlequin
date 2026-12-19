# 165 · ET-GESS: gradient-free ensemble transport + shifted-ellipse Suwa–Todo

A zeroth-order sampler. No engine here calls `grad`. It combines
fixed-width elliptical level-set moves, ensemble-fitted triangular transport, an
annealing bridge with log Z, and white-box structure engines for latent fibers, Markov
chains and affine-bottleneck GLMs. CPU, JAX x64.

| File | Spec item | What it does |
| --- | --- | --- |
| `kernels.py` | Upgrades 1, 2 | `ellipse_st`: shifted-ellipse Suwa–Todo with P = 32 slots, no `while_loop`. `t_scale_gibbs`: per-coordinate Student-t scales. `csir_step`. Slot-move primitive. |
| `transport.py` | Upgrade 3 | Variance-DAG order, rank-3 location-scale triangular map (linear log-scale soft-clamped at ±15, Huberized quadratic shift `h²/√(1+(h/15)²)`), BIC mixture with an overlap gate. Responsibility-augmented (c, z) target, so component swaps are exact. |
| `etgess.py` | Escape 2 | Adaptive-ESS β bridge from a product-t reference. Pilot pass, then a replay pass with frozen schedule and transports (unbiased Ẑ). |
| `fibers.py` | Escape 1, Upgrade 4 | Finite-difference Newton plus Gauss–Hermite marginal (d_b ≤ 2), Laplace plus IS lift (d_b ≥ 3). Exact polish: per-block cSIR, centred and non-centred φ ellipse moves (ASIS). |
| `scan.py` | Escape 1, chains | Embedded-HMM pool, forward messages by `lax.associative_scan` in the log semiring, exact backward sampling. |
| `hoist.py` | Upgrade 5 | Block ellipses with η = η_rest + δu cos θ + δw sin θ (two thin matvecs per block); prefix/suffix sums give drift-free η_rest. |
| `models.py`, `nuts_ref.py`, `bench.py` | | Benchmark models, the blackjax NUTS baseline, the harness. |

`uv run pytest projects/165_etgess -q` checks exactness: slot-weight preservation, kernel
invariance under a deliberately wrong transport, transport round trip and log-det against
`jacfwd`, associative-scan path law against full enumeration, hoisted log-lik against direct
evaluation, GH marginal on a Gaussian fiber, and replay log Z.

## Deviations from the spec, and why

1. **Slot order.** A sorted log-spaced template moves micro → micro when weights are flat: lag-1
   autocorrelation was 0.74–0.88 on a whitened Gaussian. The template interleaves macro and micro
   angles in stack order instead, which gives lag-1 0.07–0.19. Exactness does not depend on the order.
2. **log Z needs frozen kernels.** If the transport is refitted from the particles it moves,
   Del Moral's unbiasedness breaks. Measured bias: +0.3 to +1.2 nats (d = 10), +5 to +7 nats
   (logistic, d = 25). `run_etgess` and `run_hoist` replay with the pilot's frozen β schedule and
   transports. Replay log Z on a 5-D Gaussian: −0.03 ± 0.07 and −0.006 ± 0.07 (16 seeds, truth 0).
3. **No GH importance lift for d_b ≤ 2.** A t₅ proposal per block gives log-weight sd 1.6, and that
   variance compounds over N blocks (k̂ = 6.4 at N = 200). GH error is 4e-9 per block. So log Z is
   the GH-marginal replay estimate plus a nested-rule error bound. The exact polish chain carries T0.
4. **Mixtures are gated.** BIC alone picked 3 affine components for the funnel, which disabled the
   triangular map. A component is now kept only if the max Bhattacharyya overlap is ≤ 0.05.
5. **Structure is declared, not traced from `jaxpr`.** Engines take `FiberModel`, `ChainModel` or
   `LinearModel`. The chain engine handles scalar latent states only.
6. **Not built:** passive secant harvesting; per-component triangular maps (with C > 1 each
   component is affine).

## Results (seed 0, CPU, `results/bench.jsonl`; first run without the overlap gate in `bench_v1.jsonl`)

q_err is the max over coordinates of the mean quantile error in reference-IQR units; lower is
better. Structured cases score the global parameters only. ET-GESS cost is in forward passes;
NUTS cost is in gradients, each about 2–4 forward passes.

| Case | ET-GESS q_err | NUTS q_err | ET-GESS cost / wall | NUTS grads / wall | Notes |
| --- | --- | --- | --- | --- | --- |
| gmm_4mode_10d | **0.119** (mode TVD 0.051) | 0.175 (TVD 0.25) | 2.0M / 9 s | 50k / 3 s | NUTS chains stick in modes. log Z −0.33 (truth 0). |
| stoch_vol_500 | **0.158** | 0.312 | 1.5M / 163 s | 392k / 10 s | 88% of path slots move per sweep. |
| student_t_10d | 0.189 | **0.037** | 1.7M / 10 s | 92k / 3 s | The pre-gate run gave 0.077; seed variation is large. |
| logistic_25 (hoisted) | 0.083 | **0.036** | ≈55k grad-equiv FLOPs / 15 s | 355k / 9 s | Replay log Z ≈ −630, 4-seed sd ≈ 1. |
| logistic_25, Laplace prior (kinked) | 0.076 | **0.037** | ≈51k grad-equiv / 14 s | 252k / 7 s | |
| eight_schools (fibers) | 0.110 | **0.016** | 2.1M / 28 s | 77k / 5 s | GH bound 0. log Z 7.82 (pilot 7.78). |
| ri_logistic N=1000, d_b=1 | 0.123 | **0.020** | 3.1M / 368 s | 182k / 83 s | GH bound 4e-6 over 1000 blocks. |
| ri_slopes 300 × 3 | 0.142 | **0.036** | 4.8M / 271 s | 200k / 32 s | IS lift moves log Z by −98 nats from Laplace (k̂ 0.25); not independently checked. |
| neals_funnel_10d | 1.80 ✗ | 0.346 | 1.7M / 10 s | 180k / 3 s | Neck (v < −2) never reached. |
| rosenbrock_10d | 0.44–0.56 ✗ | **0.056** | 2.2M / 15 s | 808k / 3 s | `asinh(h²)` cannot straighten a quadratic banana. |

## Verdict

ET-GESS wins only where gradients fail structurally: separated modes, where the exact
component swap fixes mode weights NUTS gets wrong, and the long latent chain, where the
associative-scan path draw beats NUTS's 4 × 1000 at equal accuracy budget. It is competitive
but less accurate on the hoisted GLMs. There, the hoisting does cut cost below NUTS: about 7×
fewer gradient-equivalent FLOPs.

It loses on unimodal hierarchical models, at 10–40× more forward passes, and it fails on the funnel
and Rosenbrock. Those two failures trace to the spec's own safety choices. The bounded `tanh`
log-scale and the log-growth `asinh` shift trade expressiveness for non-singular Jacobians, and
the ellipse kernel cannot make up for it within a bridge rung. Raising g_max and τ did not help
(tested 6/4 and 8/6).

One seed per case; the error bars are unmeasured.

## Follow-up patches and 3-D fiber diagnosis

1. **Transport (`transport.py`):** Replaced the bounded `tanh` log-scale with linear `g_k(h) = soft_clamp(c0_k + c_k^T h, 15)` (expanding the scale range from 12× to 3.3×10⁶× without `exp` overflow) and `asinh(h²)` with the Huberized quadratic `h² / sqrt(1 + (h/15)²)` (exact quadratic across `|h| ≤ 10`, linear in >15σ tails), plus rank-revealing QR on the bottleneck directions `W_k` and a heteroscedastic-whitened BIC re-check for location fits. The pilot → frozen-replay split and interleaved Suwa–Todo angles are unchanged.
   - Standalone fit straightens a deep Neal's funnel (`v ~ N(0, 3²)`) in both neck and mouth and collapses quadratic banana residual correlation below 0.05 (`test_transport_handles_extreme_funnel_and_quadratic_banana`).
   - End-to-end ET-GESS on `rosenbrock_10d` (`c_max=1`): `q_err` drops from 0.44–0.56 → **0.310**, `log Z = −0.38`. On `neals_funnel_10d`: `q_err` drops from 1.80 → **1.095** (still limited by ET-GESS's isotropic `t_4` tempering bridge pinching the neck at `β < 1`).
2. **Root cause of the `ri_slopes 300 × 3` −98-nat shift (`fibers.py`):** Testing a single 3-D group (`N=1`) against deterministic `15³ = 3,375`-node Gauss–Hermite quadrature (`test_single_3d_group_against_15_cubed_gauss_hermite`) ruled out any Student-t density-offset bug: IS matches `15³` GH to `< 0.002` nats per block, and Laplace actually *underestimates* `log Z` by ~0.05–0.09 nats per block (so true `GH − Laplace ≈ +15` nats across 300 blocks, opposite sign to −98!). The −98-nat shift came from drawing 1 sample per block and summing `log w_b` across all 300 blocks (`mean −0.77, sd 3.81` per block → sum `N(−231, 60²)`): by the CLT the sum is light-tailed Gaussian, so PSIS reported a misleadingly clean `k̂ = 0.25–0.28` while hiding a >100-nat Jensen collapse. `fibers.py` now uses factorized per-block SIR (`Q` draws averaged per block before summing across blocks for `d_b ≥ 3`), recovering `+13.8 ± 1.2` nats vs `+15.3` exact.

Next steps, highest value first:
- likelihood-only / prior-anchored tempering for funnels (matching `164_pura`);
- per-component triangular maps (when `C > 1`);
- reusing the pilot's samples in the reported estimate (both passes already target p);
- GPU timing, since every move is a fixed-width batch.
