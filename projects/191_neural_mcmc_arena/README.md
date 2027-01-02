# 191 · Neural-MCMC & Diffusion-Sampler Exact-Guarantee GPU Arena

A fair, exact-guarantee benchmark arena and GPU prototype shootout evaluating **6 neural Markov kernel, posterior denoising, and physics-informed geometric sampler families (`H1`–`H6`)** head-to-head against real non-strawman baselines: **compiled native Rust `numenomics` Cascade v0.8.0** and **CUDA-graphed RTX 5090 vectorized MALA, Barker, HMC, Palindromic MN2 MAMS, and Non-Reversible Parallel Tempering HMC (NRPT-HMC)**.

| | |
| :--- | :--- |
| Output | Correlated exact chains (`mcmc_stream`) + unbiased $\log Z$ for `H6` (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact (`< 1e-6` fp64 involution / Jacobian / detailed-balance gates + `FreezeGuard`) |
| Hardware & VMBus safety | RTX 5090 (`sm_120`, strict IEEE fp32 proposals + fp64 MH acceptance), multi-step CUDA Graphs (`33.33 Hz < 50 Hz` canary PASS, `18–542 MiB` peak VRAM across all Phase 2–3 runs up to `D = 512`, `<= 8 GB` budget, zero cuSOLVER inside capture) |
| CPU exactness suite | **76/76 pytest gates PASS** (`53` Phase 2 + `23` Phase 3: `< 1e-6` FP64 bijections, `Stage0Transport`, `ConformalMobius`, `LowRankWoodbury`, `RQS`, `TarFlow`, routed optimizers, `FlowMap` Path-iSIR, `HybridCascadeAugment`, & constant-chain frozen-sampler regression) |

## Quickstart

```bash
# 1. Run 100% CPU-only FP64 exactness, stationarity, and arena verification gates (76 tests)
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  /path/to/venv/bin/pytest -v projects/191_neural_mcmc_arena/tests/

# 2. Run compiled native Numenomics Cascade CPU baseline
CUDA_VISIBLE_DEVICES="" python projects/191_neural_mcmc_arena/run_gpu_arena.py --stage cascade_cpu --device cpu

# 3. Run VMBus-safe RTX 5090 Phase 2 canary + baselines + Tier 1-3 sweeps (strictly under GPU lock)
flock /tmp/rtx5090.lock env PYTHONUNBUFFERED=1 PATH="/usr/lib/wsl/lib:$PATH" \
  python -u projects/191_neural_mcmc_arena/run_gpu_arena.py --stage canary --device cuda

# 4. Run Phase 3 scaling (D=8..512), 5-pathology geometry, frontier AI & hybrid sweeps
flock /tmp/rtx5090.lock env PYTHONUNBUFFERED=1 PATH="/usr/lib/wsl/lib:$PATH" \
  python -u projects/191_neural_mcmc_arena/run_phase3_gpu.py --stage all --device cuda
```

## Architecture

- [`targets.py`](targets.py): **21 single-posterior `TARGETS`** + **4 `AMORTIZED_FAMILIES`** (100-ID + 20-OOD test banks) across 4 suites:
  - **Multimodal:** `gmm40_{2,10_asym,16,32}d`, `manywell_32d`, `slcp_5d`, `two_moons_2d`
  - **Funnel / Curvature / Heavy-Tail:** `ill_cond_gaussian_100d`, `neals_funnel_{10,20,32,50}d`, `rosenbrock_{16,32}d`, `student_t_{20,32}d` (both $\nu < D$ and $\nu \ge D$), `horseshoe_sparse_100d`
  - **Amortized Banks:** `amortized_{two_moons_2d,slcp_5d,gmm_cond_8d,hier_funnel_10d}`
  - **Expensive Oracle:** zero-tape forward-sensitivity 20-step RK4 `lotka_volterra_ode_4d` and `gp_latent_spatial_64d`, plus `CountedOracle` call metering and matching `.num` model builders.
- [`metrics.py`](metrics.py): Vectorized Vehtari (2021) rank-normalized split-$\widehat{R}$ (rejecting constant/frozen chains as `Rhat=inf, ESS=0`), Bulk/Tail Min-ESS, Bias-ESS, SW1, W2, `mode_mass_tv`, `missing_modes`, dual online (`train + warmup + sample`) vs amortized inference (`warmup + sample`) `time_to_400_ess_ms`, and exact break-even dataset count $K^*$.
- [`exactness.py`](exactness.py): FP64 `< 1e-6` unit verification gates (`verify_involution`, `verify_bijection_logdet`, `verify_mh_detailed_balance_ratio`, `verify_stationarity`, `FreezeGuard`, and `fp64_mh_accept` eliminating the FP32 $2^{24}$ roundoff trap).
- [`cuda_graph_runner.py`](cuda_graph_runner.py): Multi-step `CUDAGraphStepRunner`, `run_graphed_train_loop`, non-spinning `Event.query() + sleep(0.002)` host wait, 10s WSL2 VMBus canary, and cuSOLVER-free `pure_tensor_cholesky`.
- [`baselines.py`](baselines.py): Real compiled native `numenomics` Cascade CLI adapter + CUDA-graphed GPU MALA, GPU Barker, GPU HMC, GPU Palindromic MN2 MAMS (exact zero-sqrt $\mathrm{Spin}^+(D,1)$ Möbius kick), and GPU Non-Reversible Parallel Tempering HMC (DEO swap ladder).
- [`tier1_kernels.py`](tier1_kernels.py): `H1` (`EpistemicBarker1NFE`), `H3` (`CoarsePosteriorDenoiser` + OU-anchored `PathISIRDDMC`), and `H4` (`TrajCausalWarmupNet` → frozen Householder-rotated HMC).
- [`tier2_tier3_kernels.py`](tier2_tier3_kernels.py): `H2a` (`PalindromicGSympNet1NFE`), `H2b` (`StereographicConformalMAMS`), `H5` (`AmortizedStudentTMixtureGlobal` + `IndepMTM`, `BlockCausalARProposal`, 2-stage masked `DR-MH`, and honest locally balanced `LocalMTM` Pozza–Zanella control), and `H6` (`ExactDivPotentialNet` + online SCLD off-policy log-variance + exact RN-SMC).
- [`phase3_targets.py`](phase3_targets.py): Phase 3 scaling & geometry targets — Ladder A `amortized_gmm_cond_{8,32,64,128,256,512}d` (4 separated modes + correlated 2×2 rotated tails, exact analytical posterior & $O(D)$ `.num`), Ladder B `ill_cond_rot_{32..512}d` ($\kappa=10^4$), `hier_funnel_64d` (both black-box and white-box `.num`), `gmm_64d` (8-mode asymmetric high-barrier), and `student_t_32d` ($\nu \in \{3, 16, 32, 40\}$).
- [`phase3_frontier.py`](phase3_frontier.py): Exact SBI & PFN cross-pollinated primitives — strict `ParamGroupKind` routed optimizers (`CautiousAdamW`, 5-step `1.01`-safe `RoutedMuonOptimizer`, branchless zero-sync `RoutedPsgdKronOptimizer`), `Stage0Transport` ($T_0$), cancellation-free `Spin+(D,1)` `ConformalMobiusLayer`, cuSOLVER-free `LowRankWoodburyBase`, `SBIHighDFlowProposal`, 8-bin `BatchedRqsSplineProposal`, 4-patch causal `TarFlowProposal`, `LoopedMesaIRLSWarmupNet`, `SpinorLoopedMacaronBarker`, and Exact-JVP `MeanFlow` / JVP-free `UhfmFlowMap` (`EndpointX`) wrapped in exact linear-Gaussian `PathISIRDDMC`.
- [`phase3_hybrid.py`](phase3_hybrid.py) & [`run_phase3_gpu.py`](run_phase3_gpu.py): Strictly `T2`-invariant `FreezeGuard`-protected `HybridCascadeAugment` + 4-stage RTX 5090 Phase 3 benchmark driver (`p3_scaling`, `p3_geometry`, `p3_frontier_ai`, `p3_hybrid`).

## Metric Accounting Conventions

To prevent metric mixing across tables:
- **`t400_on` (`online_time_to_400_ess_ms`)**: wall-clock ms to reach `400` Bias-ESS including `train_s + warmup_s + (400 / BiasESS) * sample_s`.
- **`t400_am` (`amortized_infer_time_to_400_ess_ms`)**: per-dataset inference ms to reach `400` Bias-ESS (`warmup_s + (400 / BiasESS) * sample_s`, excluding one-time `train_s`).
- **`Ev/bESS` (`evals_per_min_ess` in JSON)**: `(oracle_eval_calls + oracle_grad_calls) / BiasESS`, where `BiasESS = 1 / (1 / MinESS + max_j excess_bias_j^2)` with `excess_bias_j^2 = max(0, z_mean_j^2 - 4 * mc_mean_floor) + 0.5 * max(0, z_std_j^2 - 4 * mc_std_floor)` (the `4×` / $2\sigma$ finite-sample floor prevents unbiased exact chains from taking spurious penalty across high-dimensional coordinates).
- **CUDA-Graph Capture Accounting**: Each CUDA-graph runner snapshots and restores `CountedOracle` counters across its single eager `compile(warmup_steps=1)` capture pass; note that this eager warmup replay still advances the state by one graph chunk (`k_graph` transitions of untimed burn-in, ~1–17% of sampling steps depending on `k_graph`).
- **`K*`**: exact break-even number of unseen datasets where amortized `train_s + K * t400_am` beats online baseline `K * t400_on`.

## Empirical RTX 5090 + Compiled Cascade Results

All raw post-patch JSON telemetry is archived in [`results/`](results/): [`gpu_arena_canary.json`](results/gpu_arena_canary.json), [`gpu_arena_baselines.json`](results/gpu_arena_baselines.json), [`gpu_arena_tier1.json`](results/gpu_arena_tier1.json), [`gpu_arena_tier2.json`](results/gpu_arena_tier2.json), and [`gpu_arena_tier3.json`](results/gpu_arena_tier3.json).

### 1. Non-Strawman Baselines Reality Check (`results/gpu_arena_baselines.json`)

| Target | `numenomics_cascade` (CPU Rust v0.8.0) | Strongest GPU Baseline (RTX 5090) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `student_t_20d_nu25` | **PASS**: `t400_on = 18.5 ms` (`sample = 0.03 s`), $\widehat{R}=1.006$, BiasESS `733.5`, SW1 `0.039` | `gpu_hmc`: FAIL ($\widehat{R}=1.029$), BiasESS `3847.1`, `Ev/bESS = 111.8`, `t400_on = 1002.8 ms` | Compiled Rust Cascade crushes smooth unimodal targets. |
| `ill_cond_gaussian_100d` | **PASS**: `t400_on = 962.6 ms` (`sample = 1.07 s`), $\widehat{R}=1.006$, MinESS `1195.2`, BiasESS `442.6` | `gpu_hmc`: FAIL ($\widehat{R}=1.808$, `acc=48.2%`), BiasESS `167.1`, `Ev/bESS = 2573.9`, `t400_on = 1061.4 ms` | Honest wall-clock ceiling for online 100D sampling. |
| `gp_latent_spatial_64d` | **PASS**: `t400_on = 101.4 ms` (`sample = 0.06 s`), $\widehat{R}=1.008$, MinESS `1339.6`, SW1 `0.019` | `gpu_hmc`: FAIL ($\widehat{R}=1.103$), BiasESS `868.2`, SW1 `0.014`, `Ev/bESS = 495.5`, `t400_on = 1299.7 ms` | Strong compiled reference on 64D spatial LGCP. |
| `gmm40_10d_asym` (40 modes) | **FAIL**: `38/40` missing modes, TV `0.958`, $\widehat{R}=1.530$ | `gpu_nrpt_hmc`: **`0/40` missing modes**, TV `0.095`, $\widehat{R}=1.120$, BiasESS `344.2`, `Ev/bESS = 4464.6`, `t400_on = 974.2 ms` | GPU NRPT-HMC sets the real online multimodal bar; local GPU baselines miss `22–24/40` modes. |
| `manywell_32d` (4 marginal modes) | **FAIL**: `2/4` missing modes, TV `0.500`, $\widehat{R}=1.736$ | `gpu_nrpt_hmc`: **`0/4` missing modes**, TV `0.024`, $\widehat{R}=1.156$, MinESS `280.5`, `t400_on = 2394.7 ms` | GPU NRPT-HMC dominates online high-barrier multimodal targets. |
| `neals_funnel_20d` | **FAIL** (`cascade_blackbox`): $\widehat{R}=1.347$, BiasESS `1.6` | All GPU baselines FAIL ($\widehat{R}=1.452\text{–}2.987$, BiasESS `2.7–3.2`) | Centered 20D funnel breaks all unconditioned black-box samplers. |
| `lotka_volterra_ode_4d` | — (PyTorch RK4 oracle) | `gpu_barker`: `Ev/bESS = 137.2k`, SW1 `0.642`; `gpu_hmc`: `Ev/bESS = 2.98M`, SW1 `1.294` (all FAIL) | Stiff 4D ODE ridge is hard for all unconditioned local kernels. |

### 2. Decisive Winners (Exact `< 1e-6` FP64 Invariance + Real Wins)

| Hypothesis | Regime & Target | Measured Win vs Non-Strawman Baseline | Accounting & Exactness Gate |
| :--- | :--- | :--- | :--- |
| **`H5a` Indep-MTM (`K=8, 16`) + Barker Cycle** | Amortized Multimodal (`amortized_gmm_cond_8d_ds000`) | `K=16`: **PASS** ($\widehat{R}=1.005$), MinESS & BiasESS **`8410.9`**, **`Ev/bESS = 37.6`** (**`3.69×` fewer calls/Bias-ESS** than `gpu_nrpt_hmc_ds000` `138.8`), **`t400_am = 190.9 ms`** (**`5.39×` lower** than `gpu_nrpt` `1028.9 ms`), `0/4` missing modes (TV `0.021`). `K=8`: **PASS** ($\widehat{R}=1.006$, `t400_am = 199.4 ms`). | `train_s = 0.25 s`; even **`t400_on = 438.5 ms`** beats `gpu_nrpt` (`1028.9 ms`) at **$K^* = 1$ dataset**! Pozza–Zanella control on `ill_cond_gaussian_100d` confirms `128` parallel chains (`K=1`) beat `16 × K=8` Local MTM by **`8.03×` MinESS** (`130.4` vs `16.2`) and **`2.60×` fewer `Ev/bESS`** (`10.3k` vs `26.8k`). |
| **`H3` OU-Anchored `PathISIRDDMC`** | Amortized Multimodal (10 unseen ID `amortized_gmm_cond_8d` + `slcp_5d_ds000`) | **`5/10` datasets PASS** all gates (vs `0/10` for `gpu_nrpt`, `6/10` for CPU `cascade`), median **$\widehat{R}=1.0099$**, median MinESS **`5396.8`**, median BiasESS **`3028.9`**, **`0/40` missing modes** across all 10 datasets (TV `0.024`), **`Ev/bESS = 84.3`** (**`2.90×` fewer calls/Bias-ESS** than `gpu_nrpt` `244.4`, with **0 target grads during denoising**), `t400_am = 576.0 ms` (`1.67×` lower than `gpu_nrpt` `959.8 ms`). Best `slcp_5d` mode TV (`0.088` vs `0.125`). | `train_s = 0.97 s`; break-even **$K^* = 3$ datasets** vs `gpu_nrpt`! Exact even completely untrained via OU telescoping. |
| **`H1` `EpistemicBarker1NFE` (`M=4` fused `bmm`)** | Amortized ID (10 ds) & **OOD Safety Stress Test** (5 prior-shifted OOD `gmm_cond_8d` ds) | **ID (10 ds):** `Ev/bESS = 53.8` (**`4.54×` fewer calls/Bias-ESS** than `gpu_nrpt` `244.4`), `0/40` missing modes, `t400_am = 661.6 ms` (`0/10` PASS at `Rhat=1.111`). **OOD (5 ds):** epistemic gate auto-spiked **`4.46×`** (`0.100 → 0.446`), preserving median **BiasESS `334.5`** (`Ev/bESS = 51.9`, `t400_am = 651.2 ms`) vs `M=1` ungated collapse to **BiasESS `63.8`** (`Ev/bESS = 271.9`, `t400_am = 1496.2 ms`) — **`5.24×` higher OOD Bias-ESS** and **`5.24×` fewer OOD calls/Bias-ESS**! | `< 1e-6` algebraic DB with state-dependent $\epsilon(\theta)$; ID `train_s = 7.48 s`, break-even **$K^* = 26$ datasets** vs `gpu_nrpt`. *Honest ODE caveat below.* |
| **`H4` `TrajCausalWarmupNet` (`32` steps → Frozen HMC)** | Zero-Shot Warmup (`D=8..24` meta-train → `D=64, 100` test, `96` warmup grad calls/chain) | **`gp_latent_spatial_64d`:** beats BOTH `warm40` and `warm180` on **`Ev/bESS` (`332.3` vs `827.2 / 391.8`)**, **`SW1` (`0.012` vs `0.020 / 0.015`)**, and **`t400_am` (`607.1 ms` vs `647.0 / 1900.4 ms`, `3.13×` faster than `warm180`)**, $\widehat{R}=1.081$. **`ill_cond_gaussian_100d`:** **`1.65×–2.35×` higher BiasESS** (`91.6` vs `38.9 / 55.6`), **`2.54×–2.56×` fewer `Ev/bESS`** (`1745` vs `4475 / 4423`), lower $\widehat{R}$ (`1.883` vs `2.109 / 2.120`). | Hard `FreezeGuard` — **zero stationary NN overhead**; meta-train `10.88 s` (break-even **$K^* = 9$ datasets** vs `warm180` on `gp_latent_spatial_64d`; note all GPU HMC configs still have $\widehat{R} > 1.01$ at this step budget while compiled Rust Cascade passes). |
| **`H2b` Stereographic `Spin+(D,1)` MAMS** | Heavy Tails ($\nu \ge D$ vs $\nu < D$ exact threshold test) | **`student_t_32d_nu40` ($\nu=40 \ge 32$):** **`4.58×` MinESS** (`2278.1` vs `496.9`), **`3.18×` BiasESS** (`1578.0` vs `496.9`), **`3.18×` fewer `Ev/bESS`** (`292.1` vs `927.7`), $\widehat{R}$ `1.042` vs `1.182`. **`student_t_20d_nu25` ($\nu=25 \ge 20$):** **`1.31×` BiasESS** (`1304.5` vs `996.2`), `Ev/bESS` `353.3` vs `462.7`. **$\nu < D$ (`nu=3, 2.5`):** exact Yang et al. dual signature — bulk MinESS rises `1.88×–3.66×`, while North-Pole density divergence worsens `max_norm_std_err` (`0.237` vs `0.197`; `0.397` vs `0.299`) and drops BiasESS (`35.7` vs `51.7`; `12.7` vs `22.4`)! | `< 1e-12` stereographic & geodesic reversibility; `< 1e-6` $S^{D-1}$ Jacobian. Note: warmup graph-capture overhead makes total `t400_on` (`4.23 s`) slightly slower than Euclidean MAMS (`3.12 s`) at short draw counts, while asymptotic `Ev/bESS` wins `3.18×`. |

### 3. Ruthlessly Killed Duds & Honest Caveats

| Hypothesis | Verdict | Empirical Failure Evidence |
| :--- | :--- | :--- |
| **`H2a` Palindromic 1-Grad `G-SympNet`** | **KILLED** | Exact `< 1e-6` involution, but 1 midpoint kick + shallow shears collapsed on `neals_funnel_20d` ($\widehat{R}=15.610$, BiasESS `2.7`) and `lotka_volterra_ode_4d` (BiasESS `0.0`, SW1 `2.941`, `acc=0.3%`). |
| **`H5b` Block-Causal AR (`b=4, 8`) on Funnels** | **KILLED (Hub Graphs)** | Disjoint train/test evaluation on `neals_funnel_20d`: splitting the global star-graph hub $v$ across blocks stalled (`b=4`: MinESS `85.0`, $\widehat{R}=2.094$; `b=8`: MinESS `92.1`, $\widehat{R}=1.895$); full-AR `b=20` jumped `10.1×–11.0×` in bulk MinESS (`933.4`, $\widehat{R}=1.048$, BiasESS `3.8`) at **`4.65×` slower training** (`12.31 s` vs `2.65 s`), pinpointing sparse local Markov blankets as the only valid Block-AR regime. |
| **`H6` Online `ExactDivPotential` + SCLD LV + RN-SMC** | **KILLED (Online)** | Crushed by CUDA-graphed `gpu_nrpt_hmc_online` across all 3 online targets: `gmm40_10d_asym` (`26/40` missing modes, `log_z_err = 2.26`, `t400_on = 309.5 s` vs `2.12 s` = **`146.3×` slower**), `manywell_32d` (`2/4` missing modes, `log_z_err = 8.83`, `t400_on = 303.7 s` vs `1.48 s` = **`205.1×` slower**), `neals_funnel_20d` (`log_z_err = 19.64`, `t400_on = 206.9 s` vs `25.1 s` = **`8.26×` slower**). |
| **`H1` Single-Target Online ODE (`lotka_volterra_ode_4d`)** | **MIXED / HONEST CAVEAT** | Under strict disjoint train/test seeds (`train_oracle_grad_calls = 26,944`, `train_s = 10.10 s`), `h1_epistemic_barker_ode` beat `gpu_hmc_ode` by **`15.6×` on `Ev/bESS`** (`85.2k` vs `1.33M`, SW1 `0.831` vs `1.097`), **but trailed plain non-neural `gpu_barker_ode`** (`Ev/bESS = 59.6k`, SW1 `0.655`, `BiasESS = 0.4` vs `0.2`). `H1` earns its keep in **amortized multi-dataset + OOD regimes**, not single-target online training from scratch. |

### 4. Scientific Honesty Notes

1. **Compiled Rust Cascade Reality Check:** On cheap smooth/low-barrier analytic targets, native compiled Rust `numenomics_cascade` still beats GPU PyTorch dispatch (`t400_on = 18.5 ms` on `student_t_20d_nu25`, `101.4 ms` on `gp_latent_spatial_64d`, `962.6 ms` on `ill_cond_gaussian_100d`, and `13.7 ms` median `infer_t400` on `amortized_gmm_cond_8d` where `6/10` pass). Neural kernels earn their keep specifically on **amortized high-barrier multimodal posteriors (`H5a`, `H3`)**, **OOD-protected amortized proposals (`H1`)**, **zero-shot high-$D$ GPU warmup (`H4`)**, and **$\nu \ge D$ conformal heavy tails (`H2b`)**.
2. **Black-Box Cascade Label:** `neals_funnel_20d` is written via `z ~ flat(); potential(z) += ...` in `.num`, testing `cascade_blackbox` (hiding the hierarchical DAG from Cascade's white-box non-centering pass).
3. **SLCP Finite-Reference Variance:** On `amortized_slcp_5d_ds000`, all 3 GPU samplers (`gpu_nrpt`, `h1`, `h3`) achieve `0` missing modes (`H3` best mode TV `0.088`, `H1` `53.4×` fewer `Ev/bESS` than `gpu_nrpt`) while sharing `W2 ≈ 8.86–8.91` (`BiasESS = 2.0`) due to extreme finite-reference tail variance.

## Phase 3: Dimension Scaling (`D = 8..512`), 5-Pathology Matrix & Frontier AI Cross-Pollination

All raw Phase 3 RTX 5090 JSON telemetry is archived in [`results/`](results/): [`phase3_scaling.json`](results/phase3_scaling.json) (77 rows), [`phase3_geometry.json`](results/phase3_geometry.json) (66 rows + 5-dataset 32D OOD summary), [`phase3_frontier_ai.json`](results/phase3_frontier_ai.json) (16 optimizer + 27 architecture rows), and [`phase3_hybrid.json`](results/phase3_hybrid.json) (14 composable hybrid rows). Peak VRAM stayed **`18–542 MiB`** across all runs up to `D = 512`.

### 1. Ladder A — Amortized Multimodal + Correlated Scaling (`D = 8 → 512`, `phase3_scaling.json` & `phase3_hybrid.json`)

| Dim | Strongest Baseline (`Cascade` CPU / `gpu_nrpt_hmc`) | `h5a_sbi_highd_flow` (AdamW / **PSGD-Kron**) | `hybrid_sbi_mesa_hmc` (`H5a` + Frozen `H4` HMC) | `h3_uhfm` / `h1_m4` (Killed above `D=8`) |
|---:|---|---|---|---|
| **8** | `cascade` **PASS** (`t400 = 4.7 ms`, `bESS 595`); `nrpt` **PASS** (`bESS 2738`, `Ev 140.3`) | **PASS** (`Rhat 1.001`, `bESS 4460`, `Ev 70.9`, `K* = 4`) | **PASS** (`Rhat 1.002`, `bESS 2807`, `433 ms`, `global_acc 96.3%`); `hybrid_sbi_macaron` **PASS** (`bESS 14478`, `Ev 20.4`) | `h1_m4` `bESS 373` (`Ev 46.5`); `h3_ddpm_k8` **PASS** (`bESS 4012`, `Ev 74.7`) |
| **32** | `cascade` (`bESS 133`, `63.2 ms`); `nrpt` (`bESS 565`, `Ev 680.6`, `1059 ms`) | AdamW: `bESS 771` (`Ev 410`). **PSGD-Kron:** **`bESS 4036`** (`Ev 78.3`, `663 ms`). **`TarFlow` (AdamW):** **PASS** (`Rhat 1.004`, `bESS 3282`, `Ev 96.4`, `tr 1.10 s`) | **PASS** (`Rhat 1.006`, **`bESS 9667`**, **`Ev 33.8`** [`20.1×` fewer calls than `nrpt`!], **`t400_am = 297.3 ms`**, `global_acc 56.3%`) | `h3_uhfm` `bESS 3.4` (`Ev 88.8k`); `h1_m4` `bESS 0.4` (`Ev 44.6k`) — **COLLAPSE** |
| **64** | `cascade` (`bESS 357`, `71.7 ms`); `nrpt` (`bESS 1030`, `Ev 373`, `1689 ms`) | `bESS 363` (`Ev 872`, `1413 ms`, `K* = 15`) | — | `h3` full/partial `bESS 0.5 / 1.2`; `h1_m4` `bESS 0.2` — **COLLAPSE** |
| **128** | `cascade` (`bESS 67.7`, `260 ms`); `nrpt` (`bESS 467`, `Ev 822`, `1690 ms`) | AdamW: `bESS 43.9` (`Ev 7205`). **PSGD-Kron:** **`bESS 242.2`** (`Ev 1306`, `1604 ms`) vs `DiagStudentT` `bESS 1.4` | **`bESS 745.5`** (`Rhat 1.040`, `Ev 438.3`, **`t400_am = 596 ms`**, `global_acc 1.36%`) vs `hybrid_sbi_macaron` `bESS 4.1` | `h3` `bESS 0.8–0.9`; `h1_m4` `bESS 0.1` — **COLLAPSE** |
| **256** | `cascade` (`bESS 297`, `132 ms`); `nrpt` (`bESS 441`, `Ev 639`, `1167 ms`) | `bESS 2.7` (`Ev 82.5k`) | `bESS 807.7` (`Ev 271.4`, `524 ms`, **`global_acc = 0.00%`** — see Forensic Note 1!) | `h3` `bESS 0.1–0.2`; `h1_m4` `bESS 0.1` — **COLLAPSE** |
| **512** | `cascade` (`bESS 167`, `409 ms`); `nrpt` (`bESS 88.2`, `Ev 3197`, `2193 ms`) | `bESS 1.5` (`Ev 75.5k`, `407 MiB` VRAM) | — | `h3` `bESS 0.1`; `h1_m4` `bESS 0.1` — **COLLAPSE** |

### 2. Ladder B & 5-Pathology Geometry Matrix (`phase3_scaling.json` & `phase3_geometry.json`)

- **Full-Block Rotated Anisotropy (`ill_cond_rot_{32,64,128,256,512}d`, $\kappa=10^4$):** Native compiled Rust **`numenomics_cascade` dominates at every dimension** (`SW1 0.012–0.014`, `bESS 154.5–323.6`, `t400 = 210–1763 ms`), while rank-4 Householder `H4` (`TrajCausal` & `LoopedMesaIRLS`) hits an exact algebraic rank ceiling on $D/2$ independent rotated 2×2 blocks (`bESS 0.0–2.9`). On axis-aligned `ill_cond_gaussian_100d` and smooth `gp_latent_spatial_64d`, `H4` still cuts GPU oracle calls `2×` vs 180-step warmup (`bESS 789–1079` on 64D GP).
- **Heavy-Tail Boundary Sweep (`student_t_32d`, $\rho=0.6$, $\nu \in \{3, 16, 32, 40\}$):** **`H2b` Stereographic `Spin+(D,1)` MAMS PASSED ALL 4 regimes** ($\widehat{R}=1.003\text{–}1.009$), delivering **`13.5×–20.8×` higher `BiasESS` & fewer `Ev/bESS` than Euclidean MAMS** at $\nu \ge 16$ (`nu=16`: `bESS 5306` vs `256`, `Ev 40.5` vs `841`; `nu=32`: `3035` vs `224`, `Ev 70.9` vs `959`; `nu=40`: `3188` vs `220`, `Ev 67.5` vs `979`) and `2.7×` even at `nu=3` (`bESS 77.2` vs `28.5`, though still attenuated `40×–69×` by North-Pole curvature relative to $\nu \ge 16$).
- **Funnels (`neals_funnel_20d`, `hier_funnel_64d`, `amortized_hier_funnel_10d`):** Centered funnels remain unsolved for all black-box samplers (`bESS 0.0–4.6`), and `gpu_hmc` (`bESS 99.4`) beats unconstrained amortized neural proposals (`bESS 2.0–6.6`) by `15×–50×` on `amortized_hier_funnel_10d`.
- **High-Barrier Online Multimodal (`gmm40_10d_asym`, `manywell_32d`, `gmm_64d`):** Without amortized training data, CUDA-graphed **`gpu_nrpt_hmc`** remains the undisputed online multimodal king (`m = 2/0/0`, `bESS 103 / 76 / 111`, `1.48–2.08 s`), while Cascade misses `38/40`, `2/4`, and `5/8` modes.
- **32D OOD Prior Shift (5 shifted datasets on `amortized_gmm_cond_32d`):** **`h5a_sbi_highd_flow`** (`median bESS 111.3`, `0` missing modes, `Ev 2405`, `t400 2.22 s`) beat `h1_m4_gated` (`median bESS 0.024`, `1` missing mode, despite `eps` spiking to `0.769`) by **`4,670×`** because **`Stage0Transport` ($T_0$)** gives exact linear equivariance under observation shifts whereas isotropic Student-$t$ Barker fallback collapses in 32D!

### 3. Frontier AI Cross-Pollination (`phase3_frontier_ai.json`)

- **Optimizer Shootout (`AdamW` vs `C-AdamW` vs `Muon` vs `PSGD-Kron` on `H5a` `SBIHighDFlow`):**
  - `32D`: **`PSGD-Kron`** (`bESS 4036.4`, `Ev 78.3`, `tr 4.00 s`, NLL `24.08`) > `C-AdamW` (`2283.6`, `Ev 138.5`, NLL `22.84`) > `AdamW` (`1205.8`, `Ev 262.2`, NLL `23.00`) > `Muon` (`541.7`, `Ev 583.7`, NLL `21.66`).
  - `128D`: **`PSGD-Kron`** (`bESS 242.2`, `Ev 1306`, `tr 4.12 s`, NLL `88.55`) > `C-AdamW` (`117.0`, `Ev 2702`, NLL `84.25`) > `AdamW` (`34.2`, `Ev 9259`, NLL `85.37`) > `Muon` (`19.9`, `Ev 15866`, NLL `83.95`).
  - **`PSGD-Kron` delivers `3.35×` (`32D`) to `7.08×` (`128D`) higher MCMC `BiasESS` than `AdamW`** (and `7.45×–12.17×` over `Muon`) at matched step budgets. On `H3` (`32D`), ALL 4 optimizers scored identical `bESS = 1.0`, proving `H3`'s 32D cliff is structural, not optimization-limited.
- **Architecture Shootout:**
  - `H5a` Proposals: `D=8` **`BatchedRqsSpline`** **PASS** (`bESS 14,025`, `Ev 22.5`) > `SBIHighDFlow` **PASS** (`13,519`) > `TarFlow` **PASS** (`11,579`) > `DiagStudentT` **PASS** (`9,087`). `D=32` **`TarFlow`** (4-patch causal transformer flow) was the **only architecture to PASS under AdamW** (`Rhat 1.004`, `bESS 3,282`, `Ev 96.4`, `tr 1.10 s`, `tv 0.007`) > `SBIHighDFlow` (`2,301`) >> `DiagStudentT` (`213.5`).
  - `H3` Denoisers: Phase 2 exact path-space KL **`DDPM-OU (K=8)`** (`8D` **PASS** `bESS 4,012`; `32D` `bESS 215.2`) beat BOTH Exact-JVP `MeanFlow` (`8D`: `1006 / 73`; `32D`: `29.7 / 19.5`) and JVP-free `UhfmFlowMap` (`8D`: `1066 / 13`; `32D`: `75.5 / 1.9`). Deterministic ODE flow-maps accumulate stochastic bridge mismatch as `K` rises (`K=2` beats `K=4`).
  - `H1` (`32D`): `SpinorLoopedMacaron` (`bESS 0.4` ID, `0.0` OOD) could not rescue `H1`'s 32D collapse.
  - `H4`: `TrajCausalWarmupNet` (`gp_latent_64d`: `bESS 789`) edged `LoopedMesaIRLS` (`588`) on smooth targets, while `LoopedMesaIRLS`'s Tukey OOD shield improved stability on `neals_funnel_20d` (`4.6` vs `3.5`) and `ill_cond_rot_256d` (`2.9` vs `0.0`).

### 4. Phase 3 Forensic Notes (Full Scientific Honesty)

1. **Exact $O(D)$ Full-Space IMTM Wall at `D = 256` (`phase3_hybrid.json`):** `hybrid_sbi_mesa_hmc` had true live global mode-hopping at `8D` (`global_acc = 96.3%`), **`32D` (`56.3%`, PASS, `bESS 9,667`, `Ev 33.8`)**, and thin live hopping at **`128D` (`1.36%`, `bESS 745.5`)**, **but `global_accept_rate = 0.00%` at `256D`!** Its `bESS = 807.7` at `256D` came entirely from amortized warm-start initialization (`init ~ q_phi`) + frozen rotated HMC (`local_acc = 80.9%`), motivating a pre-freeze warmup acceptance gate (`use_global = false` if `< 1%`) + subspace/block IMTM for `D >= 128`.
2. **Pilot Kurtosis Mis-Routing (`hybrid_cascade_auto`):** On `student_t_32d_nu3`, 32 un-converged pilot Barker steps failed to visit the heavy tails and estimated `pilot_nu_hat = 67.2`, erroneously routing `nu=3` INTO `stereographic_mams` (`bESS 30.9`); on `student_t_32d_nu40`, it estimated `pilot_nu_hat = inf`, routing `nu=40` OUT into `rotated_hmc` (`bESS 1,217` vs specialist `H2b` `3,188`). `H2b` must be opt-in or gated by a *converged* tail diagnostic — never a 32-step un-converged pilot!
3. **White-Box Funnel Compiler Observation (`hier_funnel_64d_whitebox`):** `cascade_whitebox` produced bit-for-bit identical metrics (`Rhat 1.230`, `mESS 14.7`, `bESS 3.9`, `SW1 1.290`) to `cascade_blackbox`, indicating `numenomics` v0.8.0 did not auto-non-center `alpha: real[G] ~ normal(mu, exp(0.5 * v))` — a separate non-neural `.num` compiler opportunity.
4. **NLL vs. Mass-Covering MH Efficiency (`PSGD-Kron` vs `Muon`):** `Muon` achieved the lowest training NLL (`21.66` / `83.95`) yet the worst MCMC `BiasESS` (`542` / `20`), whereas `PSGD-Kron` had slightly higher NLL (`24.08` / `88.55`) yet **`7.45×–12.17×` higher `BiasESS` than `Muon`** (`3.35×–7.08×` over `AdamW`) because Lie-group whitening preserves mass-covering tails required for low-variance importance weights $\pi / q$.

## Final Verdict for `numenomics` Rust Graduation (Modular Hooks — NOT a Monolith)

Do **not** replace Cascade or graduate a blind auto-routing monolith. Graduate **3 orthogonal, strictly `T2`-exact modular trait hooks** (and **KILL `H1` above `D=8` and `H3` as a general sampler**):

1. **`GlobalProposalIMTMHook` (Priority 1 — Flagship):** Consumes `numenomics-sbi` posteriors (`Stage0Transport T_0` + `BatchedRqsSpline` [$D\le 8$] / `TarFlow` or `SBIHighDFlow` [$D>8$], trained with **`PSGD-Kron`** or `C-AdamW`) inside a $K=8..16$ Independent Multimodal MTM cycle interleaved with Cascade's native HMC/MAMS local kernel, guarded by a pre-freeze warmup `global_acc >= 1%` gate (retaining warm-start init without wasted full-space IMTM evals at `D >= 256`).
2. **`StereographicConformalMamsHook` (Priority 2 — Heavy-Tail Specialist):** Exact `Spin+(D,1)` stereographic projection onto $\mathbb{S}^D$ + geodesic MAMS (`13.5×–20.8×` win on Student-$t$ $\nu \ge 16$ at $D=32$), exposed strictly as an opt-in mode or behind a *converged* tail-index diagnostic.
3. **`FrozenWarmupInitializerHook` (Priority 3 — Scoped GPU Batch Warmup):** `TrajCausalWarmupNet` + `FreezeGuard` (zero stationary NN overhead) scoped strictly to smooth/axis-aligned/low-rank GPU targets (`gp_latent_spatial_64d`), deferring to Cascade's native dense/block Fisher metric on rotated full-block anisotropy (`ill_cond_rot`).
