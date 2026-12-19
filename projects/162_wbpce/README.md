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
| Extension | [`basins.py`](basins.py) | Not in the spec, on by default: a Laplace Student-t mixture over the Stage-2 basins (`TTConfig.basin_eps`). Above 12 reduced dimensions it is kept only when Newton leaves at least two distinct basins. |

```bash
uv run python projects/162_wbpce/benchmark.py --seeds 3     # needs cascade_baseline built (below)
uv run pytest projects/162_wbpce/test_wbpce.py -v           # spec section 8, both presets
uv run python projects/162_wbpce/pdb_bench.py --seeds 3     # posteriordb gate (needs ../apin)
(cd projects/162_wbpce/cascade_baseline && cargo build --release)
```

## Presets

`WBPCEConfig()` is the default. `WBPCEConfig.spec()` reproduces issue #59 as written. The default differs in four settings, each motivated by a failure below:

| setting | spec | default |
| :--- | :--- | :--- |
| T1 gate k̂ | 0.5 | min(1 − 1/log10 S, 0.7), so 0.70 at S = 2048 |
| defensive Student-t share | 0.02 | 0.05 |
| basin mixture | off | on, `basin_eps` 0.5 |
| Stage-4 kernels at d ≤ 12 with k̂ ≤ 1 | 4A + 4B | 4A only (pool-only) |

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

With the defaults on the same targets (three seeds, medians; [`results/bench_default.md`](results/bench_default.md), 100-D row from [`results/bench_default_c.md`](results/bench_default_c.md)):

| target | exit | calls | mean z | sd err | q err | mode mass err | log Z err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight Schools | T1 3/3 | 10.0k | 0.046 | 0.061 | 0.143 | — | 0.007 |
| Neal's funnel | T1 3/3 | 9.0k | 0.042 | 0.211 | 1.132 | — | 0.002 |
| Rotated banana (2-D) | T1 3/3 | 4.2k | 0.064 | 0.155 | 0.455 | — | 0.031 |
| 3-mode mixture | T1 3/3 | 4.4k | 0.053 | 0.055 | 0.225 | 0.009 | 0.042 |
| Rotated banana (100-D) | T0 3/3 | 99.3k | 0.083 | 0.046 | 0.177 | — | 0.024 |

All four low-dimensional targets now exit at T1 on every seed, at 4–10k calls against Cascade's 52–92k. The price is the looser gate: at d = 100, before the basin gating fixed it, one seed passed at k̂ 0.67 with Kish ESS 146 / 2048 and mean z 0.21. A 0.7 gate certifies weak runs there; trust T1 in high dimension only together with the ESS.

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
- **Caveat on the targets.** All five targets reward this design. Their conditionals are exactly Gaussian (Eight Schools, funnel, the 100-D complement) or their modes are exactly Gaussian (the mixture). The posteriordb gate below tests the opposite case.

## posteriordb gate (no exact Gaussian leaves)

Eight posteriors from posteriordb, ported to JAX in [`pdb_targets.py`](pdb_targets.py) with Stan's unconstraining transforms. [`pdb_check.py`](pdb_check.py) checks each port against BridgeStan 2.9.0 on the compiled Stan model. The log density matches up to a constant (spread ≤ 1.7e-10), gradients to 1.3e-13, constrained values to 6.6e-14. References are the posteriordb gold draws or apin's certified NUTS summaries. Errors are on constrained parameters in reference SDs. Cascade evaluates the same JAX density through a stdin/stdout pipe target (`Spec::Pipe` in `cascade_baseline`). `rnc` is project 163 with `transport=False`. Full table: [`results/pdb_bench.md`](results/pdb_bench.md).

| model | d | Cascade v0.5 | wbpce (default) | rnc (163) |
| :--- | ---: | :--- | :--- | :--- |
| wells logistic GLM | 2 | 19.3k, z 0.028 | **T1 3/3, 3.0k**, z 0.032 | 10.8k, z 0.045 |
| dogs hierarchical logistic | 2 | 26.1k, z 0.041 | **T1 3/3, 3.1k**, z 0.029 | 12.6k, z 0.027 |
| GARCH(1,1) | 4 | 38.1k, z 0.036 | T0 3/3, 96.5k, z 0.027 | **12.8k**, z 0.040 |
| ARMA(1,1) | 4 | 28.4k, z 0.027 | T0 1/1, 95.7k, z 0.083 | **12.7k**, z 0.052 |
| 2-component Gaussian mixture | 5 | 30.8k, z 0.045 | T0 3/3, 97.9k, z 0.048 (after intra-logsumexp scouting; pre-patch failed 2/3 at z 12, 16) | 132k, z 0.043 |
| HMM, 2 states | 4 | 29.2k, z 0.035 | T0 3/3, 96.5k, z 0.034 | 31.2k, z 0.054 |
| Poisson GP regression | 13 | 96.9k, z 0.048 | **fails 3/3** (z 2.2–4.6 on rho) | **fails 3/3** (z 0.6–4.6 on rho) |
| hierarchical 2PL IRT | 669 | 1 seed: 90.9k, median z 0.039, one item at z 7.5 | **fails** (z 353, 307k calls) | no result in 2 h |

Medians over seeds; `z` is the largest mean error over parameters. Fewer than three seeds means the harness's 2 h limit stopped the rest.

- **Where the white box finds structure, wbpce wins outright.** On the two GLMs it certifies at T1 with 6–9× fewer calls than Cascade and the same accuracy.
- **Where it does not, Stage 3 rarely certifies and the polish pays Cascade's full budget.** GARCH, ARMA and the HMM end at T0 with 96k calls against Cascade's 28–38k, for similar accuracy. On ARMA the pre-polish importance draws (12.7k calls, z 0.034) were better than the polished chains (z 0.083).
- **Two hard failures.** On the Gaussian mixture the scout's L-BFGS stops far from the mode (best end points 2274 nats with σ₂ = 2.1 against the reference 1.0). k̂ is then infinite and the polish cannot recover. On the GP (ρ, α, 11 latent f) the proposal misses the ρ–f coupling, and so does 163. At d = 669 Stage 3 breaks down entirely, and the meter overruns its 100k cap (blanket evaluations cost more than one call each).
- **Cascade is the only engine that is correct on all seven small models.** wbpce does not yet surpass it on posteriors without Gaussian leaves. Its advantage is real but confined to posteriors that Stage 1 can collapse.
- **Wall time** is not comparable: the Python/JAX prototype takes 2–17 min per run (up to 2 h for ARMA's scanned likelihood under load), Cascade 6–45 s through the pipe, 163 1–5 s.

### Verification suite (`test_wbpce.py`, spec section 8)

| Test | Result |
| :--- | :--- |
| Bijection round-trip (1e-11), log-Jacobian (1e-8), Schur marginal vs Gauss–Hermite quadrature (1e-10) | pass |
| Born-TT `Z = 1` over R³ (1e-12); ancestral KS test and conditional moment | pass |
| Suwa–Todo global balance (2e-3) and zero self-transitions | pass |
| T1 fast exit with k̂ under the preset's gate and moments within 3 MCSE | spec: funnel passes, Eight Schools and 2-D banana fail (k̂ ≈ 0.7, `xfail`); default: all three pass |
| Mode masses within 0.04, log Z within 0.08 | spec fails (`xfail`); default passes |
| 20-D 97%/3% narrow needle mixture via intra-logsumexp scouting | passes at T1 (6.2k calls, k̂ = −1.00, masses 0.971 / 0.029, log Z err 0.015) |
| KSD weights alone calibrate mode masses | fails (`xfail`) |
| d = 100: active plane captured, T0 polish, no NaNs | pass |
| d = 100: per-coordinate rank uniformity of the polished chains (min p > 1e-5) | borderline, non-strict `xfail`: each preset passes 2 of 3 seeds |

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
12. **Pool relevance filter.** Scout seeds in explosive regions (|φ| > 1 in ARMA) return finite log densities near −1e100 with scores near overflow, and the second-moment fits then fail (`eigh` did not converge). Points more than 1000 + 50 d nats below the best, or with |score| ≥ 1e150, are dropped from the pool and from the second wave.
13. **Basin gating.** Above 12 reduced dimensions, L-BFGS end points along a curved ridge look like separate basins until Newton merges them. The mixture is kept only if at least two basins survive Newton. Candidates with a non-finite Hessian are skipped.
14. **k̂ gate.** The gate uses the sample-size threshold min(1 − 1/log10 S, 0.7) of Vehtari et al. (2024) instead of 0.5.
15. **Pool-only polish** at d ≤ 12 runs only when the gate's k̂ ≤ 1. With a broken proposal, kernel 4A alone froze all 32 chains at their starting points.
16. **Intra-logsumexp scouting (`ScoutConfig.lse_scout=True`, off in `spec()`).** Rewrites mixture `logsumexp`/`logaddexp` nodes in the jaxpr across `beta_in ∈ {0.1, 0.01, 0.001}` (or optimizes explicit top-level branches separately when `2 ≤ C ≤ 32`) before polishing endpoints at `beta_in = 1.0`, plus early-stopping Newton (`newton_steps=8`) in `basins.py`. Fixes the `low_dim_gauss_mix` posteriordb failure (3/3 seeds at z = 0.040–0.065) and certifies the 20-D 97%/3% narrow needle mixture at T1 in 6.2k calls (masses 0.9706 / 0.0294, log Z err 0.015).
