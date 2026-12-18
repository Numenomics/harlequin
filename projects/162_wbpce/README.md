# 162 · wbpce: White-Box Pauli-Compiled Posterior Engine

A JAX prototype of the four-stage pipeline specified in [harlequin#59](https://github.com/Numenomics/harlequin/issues/59). It is benchmarked head-to-head against **Cascade v0.5.3** (numenomics `afbb3ee`) on targets with exact references.

**Can a compile → scout → factorize → polish pipeline replace Markov warmup?**

| Stage | Module | What it does here |
| :--- | :--- | :--- |
| 1 · White-box IR | [`ir_compiler.py`](ir_compiler.py) | Traces the jaxpr and propagates per-element input dependencies to split `log p` into additive factors. It unions the factor cliques with Hessian-probe sparsity. It finds the largest block that enters exactly quadratically and integrates it out with a Schur complement, reading the block Hessian with one HVP per distance-2 colour (Curtis–Powell–Reid). It prunes hub coordinates when that at least halves the HVP count. Finally it detects and non-centres scale funnels and colours the reduced graph. |
| 2 · Fermi-sea scout | [`fermi_stein.py`](fermi_stein.py) | Runs batched L-BFGS from Sobol/Student-t seeds and records whole paths. It picks landmarks by pivoted Cholesky on the density-tilted Sobolev kernel, solves the IMQ-Stein simplex QP, and splits the space with the affine-score residual. |
| 3 · Born TT | [`sobolev_tt.py`](sobolev_tt.py) | Fits a Tensor-Train amplitude `psi ~ sqrt(p)` in the algebraic-tail Legendre basis. That basis is orthonormal on R, so `Z = ‖G1‖²` exactly. Each ALS step is a closed-form Sobolev ridge solve. Sampling is exact ancestral via Legendre CDF tables, plus the Gaussian complement and a defensive Student-t. |
| Gate | [`auditor_router.py`](auditor_router.py) | PSIS k̂ (reference fit with the weakly informative prior) plus a weighted KSD ratio on all returned draws. |
| 4 · Suwa–Todo polish | [`simd_polish.py`](simd_polish.py) | Applies the order-free log-space Suwa–Todo allocator to (4A) independent Born-TT pools, (4B) red–black multiscale stencils, and (4C) chromatic sweeps or a fixed 8-step preconditioned leapfrog burst. |
| Extension | [`basins.py`](basins.py) | Optional, not in the spec: a Laplace Student-t mixture over the Stage-2 basins (`TTConfig.basin_eps`). |

```bash
uv run python projects/162_wbpce/benchmark.py --seeds 3     # needs cascade_baseline built (below)
uv run pytest projects/162_wbpce/test_wbpce.py -v           # spec section 8
(cd projects/162_wbpce/cascade_baseline && cargo build --release)
```

## Results

Three seeds per cell, medians shown. Errors are measured against exact references (i.i.d. draws or quadrature). `mean z` is the largest |mean error| over coordinates in reference SDs, `sd err` the largest relative SD error, and `q err` the largest 5–95 % quantile error in reference IQR units. Cost counts target calls: one value-and-gradient or one HVP is 1. Cascade runs its default `CascadeRunConfig` (4 × 500 draws, 100k cap). `pre-polish IS` scores the Stage-3 importance draws that Stage 4 starts from, at their own cost. Full table: [`results/benchmark.md`](results/benchmark.md).

| target | engine | exit | calls | mean z | sd err | q err | mode mass err | log Z err |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight Schools (centered, 10-D) | Cascade v0.5 | NUTS 3/3 | 91.9k | 0.068 | 0.103 | 0.323 | — | — |
| | wbpce, pre-polish IS | — | **10.0k** | **0.053** | **0.066** | **0.158** | — | 0.007 |
| | wbpce + basins | T1 2/3 | **10.0k** | **0.047** | **0.047** | 0.190 | — | 0.001 |
| | wbpce, black-box (Stage 1 off) | T0 3/3 | 96.2k | 0.862 | 0.592 | 2.200 | — | 3.035 |
| Neal's funnel (10-D) | Cascade v0.5 | NUTS 3/3 | 52.5k | 0.055 | 0.431 | 1.326 | — | — |
| | wbpce + basins | T1 3/3 | **9.0k** | **0.050** | **0.311** | 1.416 | — | 0.001 |
| | wbpce, black-box | T0 3/3 | 96.2k | 0.692 | 0.983 | 6.078 | — | 1.412 |
| Rotated banana (2-D) | Cascade v0.5 | NUTS/bridge | 56.6k | 0.094 | 0.192 | 0.845 | — | — |
| | wbpce, pre-polish IS | — | **4.0k** | **0.034** | **0.103** | **0.250** | — | 0.012 |
| | wbpce (polished) | T0 3/3 | 96.2k | 0.033 | 0.053 | 0.216 | — | 0.012 |
| 3-mode mixture (10-D) | Cascade v0.5 | bridge 3/3 | 63.6k | 0.062 | 0.045 | 0.295 | 0.018 | — |
| | wbpce (spec) | T0 3/3 | 96.5k | 2.059 | 0.744 | 7.945 | 0.400 | 22.2 |
| | wbpce + basins | T1 3/3 | **4.4k** | 0.068 | 0.063 | **0.241** | **0.007** | 0.021 |
| Rotated banana + complement (100-D) | Cascade v0.5 | NUTS 3/3 | 88.3k | 0.174 | 0.118 | 0.292 | — | — |
| | wbpce, pre-polish IS | — | **7.1k** | **0.110** | **0.103** | 0.565 | — | 0.020 |
| | wbpce (polished) | T0 3/3 | 98.3k | **0.072** | **0.044** | **0.176** | — | 0.020 |

The funnel's `sd err` and `q err` are noisy for every engine because its `x_i` have very heavy tails.

### What holds up

- **The white-box Stage 1 is the decisive idea.** On Eight Schools and the funnel, the Schur collapse integrates out every conditionally Gaussian leaf exactly (log Z to 1e-9 against quadrature), which leaves a 1–2-D problem. wbpce then matches or beats Cascade with 5–9× fewer target calls, and also returns log Z, which Cascade does not. With Stage 1 switched off, the same engine is 10–15× *less* accurate than Cascade.
- **The exact Born-TT normalisation and ancestral sampler work as specified.** On 1–2-D active subspaces the compiled proposal alone (4–10k calls) is as accurate as Cascade at 57–92k calls.
- **Affine-score splitting finds the active subspace exactly** once it is anchored with a Hessian. At d = 100 the residual has rank 2 (eigenvalues 6e4, 7e2, then 1e-11), the recovered plane matches the true one (cosines 1.000), and the complement precision is exact to 1e-15. The proposal alone (7k calls) beats Cascade's 88k-call run on mean and SD error, though not on tail quantiles. After the polish, wbpce wins at equal budget: mean z 0.07 vs 0.17, sd err 0.04 vs 0.12.
- **The Suwa–Todo allocator is exact.** Global balance holds to 2e-3 empirically, with zero self-transitions when max W ≤ S/2.

### What does not

- **The T1 fast exit rarely certifies.** PSIS k̂ lands at 0.55–1.0 even when the importance ESS is 50–98 %. The squared polynomial amplitude has near-zeros, and a few tail draws there dominate the GPD fit. The spec pipeline exited at T1 in 1 of 15 runs. With the basin component it exits in 11 of 15 (never at d = 100).
- **The Stage-4 polish is the weak stage.** At Cascade's budget it clearly improved on its own starting draws only on the two bananas. On Eight Schools it was slightly *worse* than the importance draws it started from.
- **KSD weights do not calibrate mode masses** (0.54 / 0.26 / 0.20 for true 0.60 / 0.30 / 0.10). This is the known blindness of Langevin-Stein discrepancies to well-separated mixture weights.
- **The spec's Born TT cannot represent separated modes.** M = 12 Legendre functions on one global scale cannot resolve three unit-width modes 10σ apart. The spec pipeline found the wrong masses (0.40 error, log Z off by 22), and the polish cannot reach a mode the proposal misses. The basin extension fixes this: a Laplace Student-t per Stage-2 basin, weighted by its Laplace evidence. It gives mode masses within 0.007, beating Cascade's 0.018, at 14× fewer calls.
- **Caveat on the targets.** All five targets reward this design. Their conditionals are exactly Gaussian (Eight Schools, funnel, the 100-D complement) or their modes are exactly Gaussian (the mixture). The next test that matters is real posteriors, e.g. the posteriordb models in [apin](https://github.com/Numenomics/apin). Wall time is not comparable: a Python/JAX prototype takes 10–150 s per run, compiled Cascade under 1 s.

### Verification suite (`test_wbpce.py`, spec section 8)

| Test | Result |
| :--- | :--- |
| Bijection round-trip (1e-11), log-Jacobian (1e-8), Schur marginal vs Gauss–Hermite quadrature (1e-10) | pass |
| Born-TT `Z = 1` over R³ (1e-12); ancestral KS test and conditional moment | pass |
| Suwa–Todo global balance (2e-3) and zero self-transitions | pass |
| T1 fast exit with k̂ < 0.5 and moments within 3 MCSE | funnel passes; Eight Schools and 2-D banana fail (k̂ ≈ 0.7), marked `xfail` |
| Mode masses within 0.04, log Z within 0.08 | spec pipeline fails (`xfail`); basin extension passes |
| KSD weights alone calibrate mode masses | fails (`xfail`) |
| d = 100: active plane captured, T0 polish passes per-coordinate rank uniformity, no NaNs | pass |

## Deviations from the spec, and why

1. **Schur anchor.** The spec evaluates the marginal at `theta_B = 0` and adds `g^T Q^{-1} g / 2`. On Eight Schools those are two numbers of size `exp(2|log tau|)` that cancel, and the marginal returned garbage (mean error 4.6e5). The marginal is now evaluated at the exact conditional mode, one Newton step for a quadratic block, which costs one extra value.
2. **Hub pruning.** Collapsing `mu` together with the eight `theta_j` puts every leaf at distance two from every other, so each evaluation costs 9 HVPs. Leaving `mu` sampled costs 1 HVP.
3. **Σ floor.** The top-quartile spread of L-BFGS iterates collapses onto the mode (Σ ≈ 1e-11). It is floored by the diagonal of a preliminary affine-score fit's inverse, capped by the pool variance (multimodal pools make that fit nearly singular).
4. **Hessian-anchored split above 12 dimensions.** A d²-parameter affine regression on correlated L-BFGS paths was too ill-conditioned at d = 100 (log Z error 2800). One exact Hessian at the best scouted point (d HVPs) gives an exactly rank-2 residual on the banana target and the complement precision to 1e-15. The spec's regression is kept for d ≤ 12.
5. **Residuals are covectors.** Directions from the Σ-whitened residual matrix map back with `Σ^{-1/2}`, not `Σ^{1/2}`.
6. **Born-TT capacity.** M = 12 and r = 10 (spec) stay for d_act > 3. A 1–3-dimensional active subspace uses M = 32 and r = 24, which are cheap there. Ridge on a core equals a penalty on `∫psi²` because the basis is orthonormal on R. It is chosen per refinement round from {1e-3, 1e-2} by an importance estimate of χ²(p‖q) on the fresh batch. Smaller ridges win that holdout but put oscillating zeros into the tails, which PSIS punishes.
7. **Refinement.** Up to 6 adaptive rounds of 256 proposal draws, stopping at 90 % batch ESS. These replace the spec's 1–2 MaxVol rounds.
8. **Gate on every returned draw.** The first version judged only the first 1024 of 2048 draws and passed a run whose single dominating weight sat in the second half.
9. **Polish budget.** The polish stops at 100k target calls in total, Cascade's default cap.
10. **Blankets** evaluate the full reduced density (exact, slower). Re-slicing the jaxpr after collapse is future work.
11. **Normalisation test.** `Z = 1` holds to 1e-15 over R³. The spec's `1 ± 5e-4` on `[-50, 50]³` contradicts its own `|v|^-3` tails: a random 3-D TT keeps 1.2e-3 of its mass outside that box.
