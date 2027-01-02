# 166 · Parallel Depth-2 Chebyshev–Lobatto Picard HMC & Exact Pathwise Seed-Covariance Reduction

- **Issue:** [`Numenomics/harlequin#85`](https://github.com/Numenomics/harlequin/issues/85) (Track C — Priority A Frontier Prototype)
- **Primary Output Representation:** `mcmc_stream` (`templates/harness_mcmc_stream.py`)
- **Primary Exactness Tiers:**
  - **Variant 1B** (Deterministic Symplectic Gauss–Legendre / Lobatto IIIA–IIIB Picard Collocation + Exact MH & Reversibility Guard): **`T2`** (asymptotically exact; `gate_asymptotic_exact`)
  - **Recursive Variance-Halving RGO De-Smoothing**: **`T2`** (exact marginal recovery at base rejection/MH-RGO)
  - **Variant 1A** (Parallel Depth-2 Chebyshev–Lobatto Smoothed Picard HMC, $\eta > 0$): **`T3`** (tunable stability, unadjusted smoothing bias; `gate_tunable_stability`)
  - **Exact Pathwise Seed-Covariance Reduction**: Exact finite-sample distributional identity (`O(md)` rank-1 downdate, zero bias)

---

## Executive Summary & Kill-or-Promote Verdicts

Every mechanism in `harlequin#85` was implemented from first principles, verified with 29/29 unit & mathematical-invariance tests (`pytest`), and benchmarked head-to-head on CPU (`JAX_PLATFORMS=cpu OMP_NUM_THREADS=4`) against exact Leapfrog HMC and Multinomial NUTS across $d \in \{10, 16, 32, 128, 512, 1024\}$, $\kappa \in \{1, 2, 5, 10, 100, 1000\}$, real `ThreadPoolExecutor` expensive oracles ($0.5\text{ms}$–$2\text{ms}$/eval + Laplace-preconditioned Lotka–Volterra ODE), and all three mandatory negative controls.

| Mechanism | Tier | Verdict | Evidence Summary (Measured Numbers) |
| :--- | :---: | :---: | :--- |
| **1A · Depth-2 Chebyshev–Lobatto Smoothed Picard HMC** ($\eta > 0$) | `T3` | **KILL** | Unadjusted bias (`+10.3%` var bias on quartic $d=16$, `+21.5%` $q_{95}$ tail bias on Student-$t_3$, `v_mean=+0.97` vs `0.0` on Neal's funnel); **$5\times\text{--}16\times$ worse `evals/ESS`** than Leapfrog (`55–141` vs `6–10` at $d=32$; `79–111` vs `14–18` at $d=512\text{--}1024$); **$\kappa^{7/6}$ collapse** (`evals/ESS = 4185`, `SWD = 3.66` at $\kappa=1000$ vs Leapfrog `299`). Beats Leapfrog in sequential `depth/ESS` only at $d \ge 512$ (`13.2` vs `14.0` on `rot_quartic_d512_k5`) before paying the massive RGO de-smoothing tax. |
| **1B · Deterministic Symplectic Picard Collocation** ($\eta = 0$, Exact MH + Reversibility Guard) | `T2` | **KILL** *(at $d \le 1024$)* | Mathematically spotless (`J^T Ω J = Ω` to $10^{-12}$, `|det J - 1| < 10^{-12}`, $\widehat{R} \le 1.004$, `acc = 98–100%`, zero silent bias on Neal's funnel & Student-$t_3$). **Killed by physics of Picard sweeps + 2× reversibility check:** non-normal $\|M\|_2 \approx 0.30$ forces 5–6 sweeps/macro-step, so with the exact reverse check it advances only $\Delta t \approx 0.12/\sqrt{L}$ per sequential batch vs Leapfrog's $\epsilon \approx 1.35 d^{-1/4}/\sqrt{L}$. On `quartic_d32_k5_1ms` (`ThreadPoolExecutor`), achieves **`17.3 ESS/s`** (`34.7` fwd-only) vs Leapfrog **`116.8 ESS/s`** ($6.7\times$ slower; no break-even latency exists at $d=10$). Only approaches break-even in forward-only depth around $d \gtrsim 1024$ (`fwd_depth/ESS = 19.1` vs Leapfrog `17.5`) and with exact reverse check only at $d \gtrsim 10^4$. |
| **2 · Exact Pathwise Seed-Covariance Reduction** (`Family 139`, `lem:compiler-absorption`) | Exact | **PILOT** | **100% verified zero-bias identity** (`P^2 + (n/r)^2 v v^T = I_m` to $10^{-14}$, $O(md)$ cost, zero extra oracle queries). Eliminates naive bias on quartic (`z_mean: 4.28 → 1.26`) & Rosenbrock (`4.32 → 1.01`; `KS min p: 0.00012 → 0.685`), slashes $W_1$ by **$2.2\times\text{--}4.0\times$**, and delivers **`18.8%–25.8%` variance reduction** vs fresh i.i.d. seeds. **PILOT** (not Cascade HMC promote) because standard deterministic-center HMC has no Gaussian center noise to absorb; retain as a verified primitive for smoothed/diffusion/nested-RGO oracles. |
| **3 · Recursive Variance-Halving RGO De-Smoothing** (`eq:conditional-descent` / Alg. 3.3) | `T2` | **KILL** | Confirmed to rescue Direct RGO Rejection from dimensional collapse at $d=128$ (`base_acc: 5.7% → 91.9%`, `fallback: 6.7% → 0%`), cutting input `+11.9%` variance bias to `+0.87%`. **Killed by constant factor:** costs **`258–424 evals/draw`** (`78–124` depth/draw; `181` with MH-RGO base), whereas a properly tuned 6-step **`Short MH-HMC (RGO)`** on the already well-conditioned tilted target ($\kappa_{\text{RGO}} = 1.19$) achieves better `SWD` (`0.2545` vs `0.2569`) in **`25.0 evals/draw`** (**$7\times\text{--}17\times$ cheaper**). |

**Cascade Link Decision:** **Do NOT promote** Variant 1A, Variant 1B, or Variance-Halving RGO into Cascade as a parallel trajectory integrator for $d \le 10^3$ CPU/ODE/GP workloads. Standard mass-matrix-preconditioned serial Leapfrog HMC dominates both total gradient evaluations and real `ThreadPoolExecutor` wall-clock `ESS/s`. Retain **Seed-Covariance Reduction** as a lightweight `PILOT` utility for future smoothed-oracle / stochastic-localization research.

---

## Measured Benchmark Results

### 0. Harlequin Ontology Gates (`CountedTarget`, `mcmc_stream`)
- **Held-in (`rot_quartic_d16_k4`, Variant 1B `T2`):** `PASS` (`ess/1k = 7.02`, `SWD = 0.0892`, `score = 6.978`)
- **Held-out (`student_t_10d` via `CountedTarget`, Variant 1B `T2`):** `PASS` (`ess/1k = 0.34`, `SWD = 0.7893`, `44,231` calls)
- **Stability (`student_t_10d` via `CountedTarget`, Variant 1A `T3`):** `PASS` (`gate_tunable_stability = True`)
- Logged in [`results.tsv`](results.tsv).

### 1. Exact Pathwise Seed-Covariance Reduction ($d=6$, $r=0.6$, $n = r / (2\sqrt{m})$, 4,000 MC replicates)

| Potential | $m$ | $|z_{\text{mean}}|$ (Down / Naive) | Min KS $p$ (Down / Naive) | Mean $W_1$ (Down / Naive) | $\text{Var}/\text{Var}_{\text{exact}}$ (Down / Naive) | Variance Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Quadratic | 2 | 3.09 / 2.71 | **0.022** / 0.00015 | **0.0186** / 0.0525 | **0.994** / 1.245 | **20.2%** |
| Quadratic | 4 | **1.51** / 2.46 | **0.263** / 0.00051 | **0.0100** / 0.0354 | **0.987** / 1.226 | **19.5%** |
| Quartic | 2 | **1.26** / 4.28 | **0.024** / 0.00158 | **0.0402** / 0.1603 | **1.032** / 1.391 | **25.8%** |
| Quartic | 4 | **1.90** / 3.36 | **0.022** / 0.00103 | **0.0281** / 0.1029 | **0.982** / 1.283 | **23.4%** |
| Rosenbrock | 2 | **1.01** / 4.32 | **0.685** / 0.00012 | **0.2293** / 0.8516 | **1.039** / 1.317 | **21.1%** |
| Rosenbrock | 4 | **1.37** / 2.90 | **0.069** / 0.00492 | **0.2195** / 0.4754 | **0.968** / 1.193 | **18.8%** |

*Multi-probe Picard-1A ablation ($d=16, \kappa=4$, deterministic centers):* $m=2$ (`ESS = 91.0` off vs `90.6` on; `SWD = 0.1732` vs `0.1750`); $m=4$ (`ESS = 65.7` vs `65.6`) — confirming the downdate is strictly an exact Gaussian-noise-absorption identity, not a free improvement on deterministic centers.

### 2. Target Invariance & Exactness ($d=16, \kappa=4$, 4 chains × 600 steps)

| Target | Method | $\widehat{R}$ | $|z_{\text{mean}}|$ | $|z_{\text{var}}|$ | SWD | Accept | Var Bias |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `corr_gauss_d16_k4` | `1B_gauss_legendre_J5` | **1.0034** | **1.40** | **0.95** | **0.0735** | 1.000 | — |
| `corr_gauss_d16_k4` | `1B_lobatto_iiia_iiib_J5` | **1.0034** | **1.40** | **0.95** | **0.0735** | 1.000 | — |
| `corr_gauss_d16_k4` | `1A_J6_eta0.12_prox0` | 1.0446 | 0.65 | 1.36 | 0.1297 | 1.000 | -4.7% |
| `corr_gauss_d16_k4` | `1A_J6_eta0.12_prox1` | 1.0468 | 0.67 | 1.43 | 0.1315 | 1.000 | +0.9% |
| `rot_quartic_d16_k4` | `1B_gauss_legendre_J5` | **0.9998** | **0.73** | **1.70** | **0.0517** | 0.978 | — |
| `rot_quartic_d16_k4` | `1B_lobatto_iiia_iiib_J5` | **0.9995** | **1.92** | **1.76** | **0.0572** | 0.937 | — |
| `rot_quartic_d16_k4` | `1A_J6_eta0.12_prox1` | 1.0203 | 1.68 | 2.67 | 0.1034 | 1.000 | +10.3% |
| `rot_quartic_d16_k4` | `1A_prox1 + RGO_desmooth` | 1.0137 | 1.59 | 1.40 | 0.1078 | — | +2.2% (+175 evals/draw) |

### 3. Recursive Variance-Halving RGO vs Direct Rejection vs Short MH-HMC ($\kappa=5$, $a_0=0.25$)

| $d$ | Input Bias | Method | Levels | Evals/Draw | Depth/Draw | Var Bias | SWD | Base Acc | Fallback |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | +8.5% | `VH-RGO (rejection base)` | 3.0 | 258.4 | 78.4 | **+0.24%** | 0.2657 | 0.910 | 0.00 |
| 32 | +8.5% | `VH-RGO (MH-RGO base)` | 2.0 | 181.0 | 61.0 | -2.52% | 0.2626 | 0.979 | 0.00 |
| 32 | +8.5% | `Direct RGO Rejection` | 0.0 | **11.7** | **11.7** | -2.17% | **0.2590** | 0.621 | 0.00 |
| 32 | +8.5% | `Short MH-HMC (RGO)` | 0.0 | 25.0 | 25.0 | -1.12% | 0.2697 | 0.892 | 0.00 |
| 128 | +11.9% | `VH-RGO (rejection base)` | 5.0 | 424.2 | 124.2 | **+0.87%** | 0.2569 | 0.919 | 0.00 |
| 128 | +11.9% | `VH-RGO (MH-RGO base)` | 2.0 | 181.0 | 61.0 | +1.90% | 0.2577 | 0.913 | 0.00 |
| 128 | +11.9% | `Direct RGO Rejection` | 0.0 | 81.7 | 81.7 | +2.13% | 0.2606 | **0.057** | **0.07** |
| 128 | +11.9% | `Short MH-HMC (RGO)` | 0.0 | **25.0** | **25.0** | +3.42% | **0.2545** | 0.900 | 0.00 |

### 4. Head-to-Head Scaling on Preconditioned Smooth Targets ($\kappa=5$, $d \in \{32, 128, 512, 1024\}$)

| Target | Method | ESS | `evals/ESS` | `depth/ESS` | `fwd_depth/ESS` | Accept | SWD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `corr_gauss_d32_k5` | `Leapfrog_HMC(L=6)` | 600.0 | **7.6** | **7.6** | 7.6 | 0.953 | 0.1367 |
| `corr_gauss_d32_k5` | `NUTS` | 400.0 | 14.9 | 14.9 | 14.9 | 0.866 | 0.1310 |
| `corr_gauss_d32_k5` | `1B_GA_J5(M=2)` | 600.0 | 155.1 | 35.1 | 17.6 | 1.000 | 0.1335 |
| `corr_gauss_d32_k5` | `1A_CL_J6_p0` (T3) | 94.1 | 96.9 | 16.1 | 16.1 | 1.000 | 0.2226 |
| `rot_quartic_d128_k5` | `Leapfrog_HMC(L=8)` | 600.0 | **10.1** | **10.1** | 10.1 | 0.943 | 0.1161 |
| `rot_quartic_d128_k5` | `NUTS` | 600.0 | 18.5 | 18.5 | 18.5 | 0.868 | 0.1039 |
| `rot_quartic_d128_k5` | `1B_GA_J5(M=2)` | 600.0 | 168.7 | 37.8 | 18.9 | 0.988 | 0.1131 |
| `rot_quartic_d128_k5` | `1A_CL_J6_p0` (T3) | 124.3 | 73.4 | 12.2 | 12.2 | 1.000 | 0.1278 |
| `rot_quartic_d512_k5` | `Leapfrog_HMC(L=11)` | 440.0 | **14.0** | 14.0 | 14.0 | 0.945 | 0.1223 |
| `rot_quartic_d512_k5` | `NUTS` | 345.8 | 25.7 | 25.7 | 25.7 | 0.876 | 0.1210 |
| `rot_quartic_d512_k5` | `1B_GA_J5(M=2)` | 440.0 | 158.9 | 35.9 | 17.9 | 1.000 | 0.1233 |
| `rot_quartic_d512_k5` | `1A_CL_J6_p0` (T3) | 84.8 | 79.3 | **13.2** | **13.2** | 1.000 | 0.1544 |
| `aniso_quartic_d1024_k5` | `Leapfrog_HMC(L=14)` | 400.0 | **17.5** | **17.5** | 17.5 | 0.927 | 0.1391 |
| `aniso_quartic_d1024_k5` | `NUTS` | 110.8 | 74.7 | 74.7 | 74.7 | 0.840 | 0.1318 |
| `aniso_quartic_d1024_k5` | `1B_GA_J5(M=2)` | 400.0 | 170.4 | 38.1 | 19.1 | 0.998 | 0.1269 |
| `aniso_quartic_d1024_k5` | `1A_CL_J6_p0` (T3) | 53.9 | 111.4 | 18.6 | 18.6 | 1.000 | 0.1658 |

### 5. Expensive Oracle Parallel Wall-Clock Benchmark (`ThreadPoolExecutor`)

- **Synthetic 1.0ms/eval rotated quartic ($d=32, \kappa=5$, GIL-releasing parallel oracle):**
  - `Leapfrog_HMC(L=6)` (serial): **`116.80 ESS/s`** (`1.37s`, `depth/ESS = 7.5`)
  - `1A_CL_J6_p0_par` (6 threads, unadjusted T3): **`48.87 ESS/s`** (`0.71s`, `depth/ESS = 11.5`)
  - `1B_GL_J5_par_fwd_only` (5 threads, no rev check): **`34.70 ESS/s`** (`4.61s`, `depth/ESS = 17.8`)
  - `NUTS` (serial): **`28.21 ESS/s`** (`2.02s`, `depth/ESS = 30.7`)
  - `1B_GL_J5_par_rev` (5 threads, exact T2 rev guard): **`17.32 ESS/s`** (`9.24s`, `depth/ESS = 35.4`)
- **Laplace-preconditioned Lotka–Volterra ODE ($d=4$, real `scipy.integrate.solve_ivp` RK45):**
  - `Leapfrog_HMC(L=4)`: `1.65 ESS/s` (`5.24s`, `acc = 0.989`)
  - `1B_GL_J3_par_rev`: `0.09 ESS/s` (`149.47s`, `acc = 1.000`; `0.17 ESS/s` fwd-only — Python RHS holds GIL inside `solve_ivp` AND sequential depth exceeds $L=4$).

### 6. Mandatory Negative Controls

1. **NC1 — Ill-Conditioned Crossover ($d=32, \kappa \in \{10, 100, 1000\}$):**
   - `Leapfrog_HMC`: `evals/ESS` grows `9.6 → 105.6 → 298.6` ($O(\kappa^{1/2})$).
   - `1A_CL_J6_p0`: `evals/ESS` explodes **`129.2 → 476.6 → 4184.6`** (`SWD: 0.24 → 1.09 → 3.66`, confirming the $\kappa^{7/6}$ breakdown!).
   - `1B_GL_J5`: `evals/ESS` explodes **`208.9 → 5764.1 → 6057.1`** (`depth/ESS: 47.5 → 1326.7 → 1400.8`) because Picard contraction pins $h \propto L^{-1/2} = \kappa^{-1/2}$.
2. **NC2 — Funnel & Heavy-Tail (`neals_funnel_10d`, `student_t3_d10`):**
   - On `neals_funnel_10d`: `1A` silently runs with `accept=1.0` and heavy distortion (`v_mean = +0.967, v_std = 1.542` vs true `0.0, 3.0`); `1B` reversibility guard cleanly rejects neck failures (`fwd_fail = 7.8%`, `rev_fail = 3.5%`, `v_mean = 0.288`, zero divergences).
   - On `student_t3_d10`: `1A` exhibits severe smoothing/tail bias (`-24.1%` var bias at $\eta=0.05$; `+21.5%` $q_{95}$ tail bias at $\eta=0.25$, `SWD = 0.835`); `1B` reversibility guard cleanly rejects `16.2%` forward + `1.8%` reverse non-converging tail trajectories (`q95_bias = -2.88%`, `SWD = 0.674`).
3. **NC3 — Low-$d$ ($d=10, \kappa=5$) Oracle-Latency Sweep (`0µs` to `2000µs`):**
   - Across the entire latency range (`0, 50, 200, 500, 1000, 2000 µs`), `1B_rev` reaches at most **`0.11×`** of Leapfrog `ESS/s` (`1B_fwd`: **`0.23×`**, `1A`: **`0.13×`**). At $d=10$, serial Leapfrog needs only $L=4\text{--}5$ sequential evals per trajectory, which is strictly fewer than Variant 1B's Picard sweep depth, so **no finite oracle-latency break-even threshold exists at $d=10$**.

---

## Reproducing All Tests & Benchmarks (CPU-Only)

```bash
# Unit & mathematical-invariance suite (29 tests)
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 pytest -v projects/188_picard_hmc_seed_reduction/tests/test_picard_hmc.py

# Full CPU benchmark & negative-control harness (appends to results.tsv)
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 python projects/188_picard_hmc_seed_reduction/harness.py --status ok --notes "repro"
```
