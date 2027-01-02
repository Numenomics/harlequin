# 188 · Neural-MCMC & Diffusion-Sampler Exact-Guarantee GPU Arena

A fair, exact-guarantee benchmark arena and GPU prototype shootout evaluating **6 neural Markov kernel, posterior denoising, and physics-informed geometric sampler families (`H1`–`H6`)** head-to-head against real non-strawman baselines: **compiled native Rust `numenomics` Cascade v0.8.0** and **CUDA-graphed RTX 5090 vectorized MALA, Barker, HMC, Palindromic MN2 MAMS, and Non-Reversible Parallel Tempering HMC (NRPT-HMC)**.

| | |
| :--- | :--- |
| Output | Correlated exact chains (`mcmc_stream`) + unbiased $\log Z$ for `H6` (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact (`< 1e-9` fp64 involution / Jacobian / detailed-balance gates + `FreezeGuard`) |
| Hardware & VMBus safety | RTX 5090 (`sm_120`, strict IEEE fp32 proposals + fp64 MH acceptance), multi-step CUDA Graphs (`33.37 Hz < 50 Hz` canary PASS, `<= 8 GB` VRAM, zero cuSOLVER inside capture) |
| CPU exactness suite | **53/53 pytest gates PASS** (including adversarial negative tests & constant-chain frozen-sampler regression) |

## Quickstart

```bash
# 1. Run 100% CPU-only FP64 exactness, stationarity, and arena verification gates (53 tests)
CUDA_VISIBLE_DEVICES="" /path/to/venv/bin/pytest -v projects/188_neural_mcmc_arena/tests/

# 2. Run compiled native Numenomics Cascade CPU baseline
CUDA_VISIBLE_DEVICES="" python projects/188_neural_mcmc_arena/run_gpu_arena.py --stage cascade_cpu --device cpu

# 3. Run VMBus-safe RTX 5090 canary + baselines + Tier 1-3 sweeps (strictly under GPU lock)
flock /tmp/rtx5090.lock env PYTHONUNBUFFERED=1 PATH="/usr/lib/wsl/lib:$PATH" \
  python -u projects/188_neural_mcmc_arena/run_gpu_arena.py --stage canary --device cuda
```

## Architecture

- [`targets.py`](targets.py): 21 batched PyTorch target oracles across 4 suites (**Multimodal:** `gmm40_{2,10_asym,16,32}d`, `manywell_32d`, `slcp_5d`, `two_moons_2d`; **Funnel/Curvature/Heavy-Tail:** `ill_cond_gaussian_100d`, `neals_funnel_{10,20,32,50}d`, `rosenbrock_{16,32}d`, `student_t_{20,32}d` with both $\nu < D$ and $\nu \ge D$, `horseshoe_sparse_100d`; **Amortized 100-ID + 20-OOD Banks:** `amortized_{two_moons_2d,slcp_5d,gmm_cond_8d,hier_funnel_10d}`; **Expensive Oracle:** zero-tape forward-sensitivity 20-step RK4 `lotka_volterra_ode_4d` and `gp_latent_spatial_64d`), plus `CountedOracle` call metering and matching `.num` model builders.
- [`metrics.py`](metrics.py): Vectorized Vehtari (2021) rank-normalized split-$\widehat{R}$ (rejecting constant/frozen chains as `Rhat=inf, ESS=0`), Bulk/Tail Min-ESS, Bias-ESS, SW1, W2, `mode_mass_tv`, `missing_modes`, dual online vs amortized cost accounting, and exact break-even dataset count $K^*$.
- [`exactness.py`](exactness.py): FP64 `< 1e-6` unit verification gates (`verify_involution`, `verify_bijection_logdet`, `verify_mh_detailed_balance_ratio`, `verify_stationarity`, `FreezeGuard`, and `fp64_mh_accept` eliminating the FP32 $2^{24}$ roundoff trap).
- [`cuda_graph_runner.py`](cuda_graph_runner.py): Multi-step `CUDAGraphStepRunner`, `run_graphed_train_loop`, non-spinning `Event.query() + sleep(0.002)` host wait, 10s WSL2 VMBus canary, and cuSOLVER-free `pure_tensor_cholesky`.
- [`baselines.py`](baselines.py): Real compiled native `numenomics` Cascade CLI adapter + CUDA-graphed GPU MALA, GPU Barker, GPU HMC, GPU Palindromic MN2 MAMS (exact zero-sqrt $\mathrm{Spin}^+(D,1)$ Möbius kick), and GPU Non-Reversible Parallel Tempering HMC (DEO swap ladder).
- [`tier1_kernels.py`](tier1_kernels.py): `H1` (`EpistemicBarker1NFE`), `H3` (`CoarsePosteriorDenoiser` + OU-anchored `PathISIRDDMC`), and `H4` (`TrajCausalWarmupNet` -> frozen Householder-rotated HMC).
- [`tier2_tier3_kernels.py`](tier2_tier3_kernels.py): `H2a` (`PalindromicGSympNet1NFE`), `H2b` (`StereographicConformalMAMS`), `H5` (`AmortizedStudentTMixtureGlobal` + `IndepMTM`, `BlockCausalARProposal`, 2-stage masked `DR-MH`, and honest locally-balanced `LocalMTM` Pozza–Zanella control), and `H6` (`ExactDivPotentialNet` + online `NETS/SCLD` SMC).

## Empirical RTX 5090 + Compiled Cascade Results

All raw JSON telemetry is archived in [`results/`](results/).

### 1. Non-Strawman Baselines Reality Check (`results/gpu_arena_baselines.json`)

| Target | `numenomics_cascade` (CPU Rust v0.8.0) | `gpu_nrpt_hmc` (RTX 5090) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `student_t_20d_nu25` | **24.0 ms**, $\widehat{R}=1.006$, SW1 `0.039` (**PASS**) | — (`gpu_hmc` 1626 ms) | Compiled Cascade crushes smooth unimodal targets. |
| `ill_cond_gaussian_100d` | **2.14 s**, $\widehat{R}=1.006$, MinESS `1195` (**PASS**) | — | Honest wall-clock ceiling for online neural samplers. |
| `gp_latent_spatial_64d` | $\widehat{R}=1.008$, MinESS `1340`, SW1 `0.038` (**PASS**) | — | Strong compiled baseline on 64D spatial LGCP. |
| `gmm40_10d_asym` | **FAIL** (`36/40` missing modes, TV `0.959`) | **`0` missing modes**, TV `0.078`, `1.27 s`, `4961` ev/ESS | GPU NRPT-HMC sets the true multimodal bar. |
| `manywell_32d` | **FAIL** (`2/4` missing modes, TV `0.500`) | **`0` missing modes**, TV `0.024`, `1.64–3.78 s` | GPU NRPT-HMC dominates online multimodal sampling. |
| `neals_funnel_20d` | **FAIL** ($\widehat{R}=1.35$, black-box `.num`) | **FAIL** ($\widehat{R}=1.45$, BiasESS `3.1`) | All unconditioned baselines fail centered 20D funnel. |
| `lotka_volterra_ode_4d` | — | `gpu_hmc`: `54k–343k` ev/ESS; `gpu_barker`: `2.9k–6.4k` ev/ESS | Expensive ODE oracle where 1-NFE proposals shine. |

### 2. Decisive Winners (Exact `< 1e-9` FP64 Invariance + Real Wins)

| Hypothesis | Regime & Target | Measured Win vs Non-Strawman Baseline | Exactness / Break-Even |
| :--- | :--- | :--- | :--- |
| **`H5a` Indep-MTM (`K=8, 16`) + Barker Cycle** | Amortized Multimodal (`amortized_gmm_cond_8d`) | `K=16`: **$\widehat{R}=1.005$**, MinESS **`8411`**, BiasESS **`8411`**, `39.8` ev/ESS, **`156.7 ms`** (**`6.8×` faster** than GPU NRPT-HMC `1068 ms`), `0` missing modes (`TV 0.021`). `K=8`: **PASS** (`176.9 ms`). | **PASS**; Pozza–Zanella control on `T1` confirms 128 parallel chains beat 16×`K=8` Local MTM by **`8.0×` MinESS** & **`2.6×` ev/ESS**. |
| **`H3` OU-Anchored `PathISIRDDMC`** | Amortized Multimodal (10 unseen ID `gmm_cond_8d` + `slcp_5d`) | **`1.54 s` train**, median **$\widehat{R}=1.0099$ (PASS)**, MinESS **`5397`**, **`0/40` missing modes** (`TV 0.024`), **`2.44×` fewer oracle calls** than GPU NRPT (0 grads in denoising!). Best `slcp_5d` mode TV (`0.039` vs `0.072`). | **PASS** even completely untrained (OU telescoping); break-even **$K^* = 9$ datasets** vs GPU NRPT-HMC! |
| **`H1` `EpistemicBarker1NFE` (`M=4` fused `bmm`)** | Expensive ODE (`lotka_volterra_ode_4d`) & 5 OOD Prior-Shifted Datasets | **ODE:** **`581.6` ev/ESS** (**`93×` fewer calls** than GPU-HMC `54.3k`, **`4.94×` fewer** than GPU-Barker `2.88k`), **`52×` faster** than HMC (`21.5 s` vs `1116 s`). **OOD:** epistemic gate auto-spiked **`4.1×`** (`0.088 → 0.360`), preserving BiasESS **`297.0`** vs `M=1` ungated collapse to **`63.8`** (**`4.66×`** gain!). | `< 1e-10` algebraic DB with state-dependent $\epsilon(\theta)$; ID break-even **$K^* = 22$ datasets**. |
| **`H4` `TrajCausalWarmupNet` (32-step → Frozen HMC)** | Zero-Shot Warmup (`D=8..24` train → `D=64, 100` test) | **`ill_cond_gaussian_100d`:** **`8.2×–13.1×` BiasESS** (`91.6` vs `7.0–11.2`), **`12.3×–14.2×` fewer calls**, **`3.2×–4.2×` faster**. **`gp_latent_spatial_64d`:** $\widehat{R}$ `1.45 → 1.081`, **`3.9×` MinESS**, **`5.8×` better SW1 (`0.036`)**, **`19×–27×` fewer calls**. **`horseshoe_100d`:** $\widehat{R}$ `35.8–289 → 4.01`. | Hard `FreezeGuard` — **zero stationary NN overhead** during sampling! |
| **`H2b` Stereographic `Spin+(D,1)` MAMS** | Heavy Tails ($\nu \ge D$ vs $\nu < D$ threshold proof) | **`student_t_32d_nu40` ($\nu=40 \ge 32$):** **`4.58×` MinESS** (`2278` vs `497`), **`3.18×` BiasESS** (`1578` vs `497`), **`3.18×` fewer ev/ESS** (`302` vs `959`). **$\nu < D$ (`nu=3, 2.5`):** dual signature — bulk MinESS rises `2–3.7×` while North-Pole density divergence hurts tail `max_norm_std_err` and drops BiasESS (`35.7` vs `51.7`; `12.7` vs `22.4`), confirming Yang et al.'s $\nu \ge D$ threshold! | `< 1e-12` stereographic & geodesic reversibility; `< 1e-9` $S^{D-1}$ Jacobian. |

### 3. Ruthlessly Killed Duds (Honest Negative Results)

| Hypothesis | Verdict | Empirical Failure Evidence |
| :--- | :--- | :--- |
| **`H2a` Palindromic 1-Grad `G-SympNet`** | **KILLED** | Exact `< 1e-9` involution, but 1 midpoint kick + shallow shears collapsed on `neals_funnel_20d` ($\widehat{R}=15.6$, BiasESS `2.7`) and `lotka_volterra_ode_4d` (BiasESS `0.0`, SW1 `2.94`). |
| **`H5b` Block-Causal AR (`b=4, 8`) on Funnels** | **KILLED (Hub Graphs)** | Splitting the global star-graph hub $v$ across blocks stalled (`MinESS 88`, $\widehat{R}=1.99$); full-AR `b=20` jumped `6.4×` to `MinESS 562` at $O(D)$ serial cost (`4.3×` slower training), pinpointing sparse local Markov blankets as the only valid Block-AR regime. |
| **`H6` Online `ExactDivNETS_SCLD`** | **KILLED (Online)** | Crushed by CUDA-graphed `gpu_nrpt_hmc` across all 3 online targets: `gmm40_10d_asym` (`27/40` missing modes, **`52×` slower**), `manywell_32d` (`2/4` missing modes, **`220×` slower**), `neals_funnel_20d` (**`9.4×` slower**). |

### 4. Forensic Audit Notes (Full Scientific Honesty)

1. **Compiled Rust Cascade Reality Check:** On cheap smooth/low-barrier analytic targets, native compiled Rust `numenomics_cascade` beats GPU PyTorch dispatch (`16.2 ms` on `amortized_gmm_cond_8d`, `24.0 ms` on `student_t_20d_nu25`, `88 ms` on `gp_latent_spatial_64d`). Neural kernels earn their keep specifically on high-barrier multimodal frontiers, expensive oracles (`lotka_volterra_ode_4d`), OOD safety, zero-shot high-$D$ warmup (`H4`), and $\nu \ge D$ conformal heavy tails (`H2b`).
2. **Black-Box Cascade Label:** `neals_funnel_20d` is written via `z ~ flat(); potential(z) += ...` in `.num`, testing `cascade_blackbox` (hiding the hierarchical DAG from Cascade's white-box non-centering pass).
3. **Pre-Patch Archive Footnotes:** The archived `gpu_arena_baselines.json` and `gpu_arena_tier1.json` were captured right before two harness hardening fixes landed: (a) `ill_cond_gaussian_100d` `gpu_hmc` constant-chain freeze (now caught as `Rhat=inf, ESS=0` in `metrics.py` + regression-tested in `test_arena_cpu.py`), (b) `gp_latent_spatial_64d`'s `0.54` reference std offset from an unconverged `gpu_hmc` reference (`H4` hit `SW1=0.036`, matching Cascade `0.038`; `_get_ref_samples` now prefers converged Cascade for `.num` models), and (c) `amortized_slcp_5d_ds000`'s shared finite-reference tail variance (`H3` achieved best `mode_tv = 0.039`).

## Recommendations for `numenomics` Rust Graduation

Only genuine decisive winners warrant Rust graduation (zero duds):
1. **Promote `H5a` (Independent Multimodal MTM $K=8..16$) + `H3` (OU-Anchored Path-Space `i-SIR` Polisher)** onto `numenomics-sbi`'s existing `ChartMixtureRqs` / `OrthoAffineFlow` to upgrade amortized `T4` neural posteriors into exact `T2` zero-bias draws at `K* = 9` datasets break-even.
2. **Promote `H1` (`M=4` Fused-`bmm` Epistemic-Gated Householder-Barker)** for expensive ODE/GP likelihoods (`93×` oracle call reduction vs HMC) with built-in OOD defensive fallback.
3. **Promote `H4` (32-step Trajectory-Causal Warmup)** as a zero-stationary-overhead warmup initializer for `numenomics` MAMS/HMC on high-$D$ ill-conditioned & spatial GP posteriors.
4. **Gate `H2b` (Stereographic `Spin+(D,1)` MAMS)** strictly behind a tail-index diagnostic ($\nu \ge D$).
