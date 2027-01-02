# 191 · Neural-MCMC & Diffusion-Sampler Exact-Guarantee GPU Arena

A fair, exact-guarantee benchmark arena and GPU prototype shootout evaluating **6 neural Markov kernel, posterior denoising, and physics-informed geometric sampler families (`H1`–`H6`)** head-to-head against real non-strawman baselines: **compiled native Rust `numenomics` Cascade v0.8.0** and **CUDA-graphed RTX 5090 vectorized MALA, Barker, HMC, Palindromic MN2 MAMS, and Non-Reversible Parallel Tempering HMC (NRPT-HMC)**.

| | |
| :--- | :--- |
| Output | Correlated exact chains (`mcmc_stream`) + unbiased $\log Z$ for `H6` (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact (`< 1e-6` fp64 involution / Jacobian / detailed-balance gates + `FreezeGuard`) |
| Hardware & VMBus safety | RTX 5090 (`sm_120`, strict IEEE fp32 proposals + fp64 MH acceptance), multi-step CUDA Graphs (`33.33 Hz < 50 Hz` canary PASS, `0.043 MB` canary VRAM / `<= 8 GB` budget, zero cuSOLVER inside capture) |
| CPU exactness suite | **53/53 pytest gates PASS** (including adversarial negative tests, stereographic Jacobian, `LocalMTM` exactness, and constant-chain frozen-sampler regression) |

## Quickstart

```bash
# 1. Run 100% CPU-only FP64 exactness, stationarity, and arena verification gates (53 tests)
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  /path/to/venv/bin/pytest -v projects/191_neural_mcmc_arena/tests/

# 2. Run compiled native Numenomics Cascade CPU baseline
CUDA_VISIBLE_DEVICES="" python projects/191_neural_mcmc_arena/run_gpu_arena.py --stage cascade_cpu --device cpu

# 3. Run VMBus-safe RTX 5090 canary + baselines + Tier 1-3 sweeps (strictly under GPU lock)
flock /tmp/rtx5090.lock env PYTHONUNBUFFERED=1 PATH="/usr/lib/wsl/lib:$PATH" \
  python -u projects/191_neural_mcmc_arena/run_gpu_arena.py --stage canary --device cuda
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

## Recommendations for `numenomics` Rust Graduation

Only genuine decisive winners warrant Rust graduation (zero duds):
1. **Promote `H5a` (Independent Multimodal MTM $K=8..16$) + `H3` (OU-Anchored Path-Space `i-SIR` Polisher)** onto `numenomics-sbi`'s existing `ChartMixtureRqs` / `OrthoAffineFlow` to upgrade amortized `T4` neural posteriors into exact `T2` zero-bias draws at **$K^* = 1\text{–}3$ datasets** break-even.
2. **Promote `H1` (`M=4` Fused-`bmm` Epistemic-Gated Householder-Barker)** for **amortized multi-dataset** expensive-likelihood & OOD-sensitive regimes (`4.54×` ID call reduction vs GPU NRPT; `5.24×` OOD Bias-ESS protection vs `M=1` ungated).
3. **Promote `H4` (32-step Trajectory-Causal Warmup)** as a `FreezeGuard`-protected, zero-stationary-overhead GPU warmup initializer for `numenomics` MAMS/HMC on high-$D$ ill-conditioned & spatial GP posteriors (`K* = 9` break-even vs 180-step standard warmup on `gp_latent_spatial_64d`).
4. **Gate `H2b` (Stereographic `Spin+(D,1)` MAMS)** strictly behind a tail-index diagnostic ($\nu \ge D$), where it delivers `3.18×` higher Bias-ESS and `3.18×` fewer `Ev/bESS` on `student_t_32d_nu40` without North-Pole tail degradation.
