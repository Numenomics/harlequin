# 189 · Parameter-Space FFT: Circulant-Embedding Whitening & Fourier-Accelerated HMC (`harlequin#83`)

**Primary output representation:** `mcmc_stream`
**Exactness tier:** `T2` (asymptotically exact HMC with fixed post-warmup step size & mass matrix; machine-precision $< 10^{-12}$ prior covariance embedding)

## Executive Verdicts (Ruthless Kill-or-Promote Summary)

| Sub-Mechanism | Verdict | Evidence Summary |
|---|---|---|
| **1A. Exact 1D & 2D Circulant-Embedding Spectral Whitening (`O(D log D)` vs `O(D^3)`)** | **`PROMOTE`** | Machine-precision $< 10^{-12}$ covariance/Gram parity vs dense Cholesky for Matérn-3/2, Matérn-5/2, RBF. Beats Cholesky from **$D \ge 1024$** in 1D (**169–171×** higher ESS/s at $D=4096$; runs at **$D=16{,}384$** in `16.7s` with $\widehat{R}=1.009$, `40.5 ESS/s`, where dense Cholesky requires `2.15 GB` RAM and `~275s` setup) and from **$D = 4096$ ($64\times64$)** in 2D LGCP (**38×** higher ESS/s). Cleanly rejects irregular/non-stationary grids (`NonStationaryGridError`). |
| **1B. Lattice-QCD Fourier-Accelerated HMC ($k$-space mass $M(k) \propto S(k)^{-1} + \bar{h}$)** | **`PILOT`** | **Massive 29.1× ESS/s (`32.9×` fewer evals/ESS)** win on high-likelihood-curvature **periodic** lattices ($M=D$, `D=1024`: `377.9` vs `13.0 ESS/s`, $\widehat{R}=1.008$ vs `1.130`). On **padded non-periodic Toeplitz** embeddings ($M=2D$), still wins **2.7×** when likelihood curvature is very high ($\bar{h}\lambda(0) \gg 100$), but **loses** (`8.1` vs `40.5 ESS/s` at $D=16{,}384$) when data curvature is weak-to-moderate because heavy low-$k$ mass slows the uncoupled padded boundary subspace. Gate strictly to periodic lattices or high-curvature regimes! |
| **2. FFT $m$-Fold Convolution / Characteristic-Function Marginalization** | **`PILOT`** | Niche structural win **strictly for $m \ge 3$ multi-fold sums / deconvolution**: computes 16-fold exact Gamma sum density in **`0.069 ms`** (`L1 = 1.26e-4`) vs `15.5 ms` (`L1 = 9.6e-2`) for 50k MC (**225× faster, 760× more accurate**; nested quadrature is $O(Q^{m-1})$ infeasible). At $m=2$, 64-pt Gauss–Legendre is $10^4\times$ more accurate (`L1 = 2.0e-9`). |
| **3. 1D Split-Step FFT Propagation on Collapsed Non-Gaussian Cores** | **`KILL`** | Ruthlessly dominated by 64-pt Gauss–Legendre quadrature: `219–282×` slower (`4.5–7.0 ms` vs `0.016–0.032 ms`), `24×` more target evals (`1536` vs `64`), and **$10^6\text{–}10^{12}\times$ worse accuracy** (`|logZ_err| = 6.4e-3` vs `1.1e-15` on `bimodal_1d`). When $U(x)$ is already known pointwise in 1D, PDE imaginary-time propagation is an unnecessary Trotter-biased detour. |

---

## Mathematical Formulation

### 1. Exact Toeplitz/BTTB-to-Circulant Embedding (`circulant_embedding.py`)
For a uniform 1D grid ($D$ points, spacing $h$) or 2D tensor grid ($n_1 \times n_2 = D$, spacings $h_x, h_y$) with stationary covariance kernel $k(r)$ (Matérn-3/2, Matérn-5/2, RBF + nugget):
- Embed the Toeplitz (1D) or Block-Toeplitz-with-Toeplitz-Blocks (2D) matrix $K \in \mathbb{R}^{D \times D}$ into a symmetric circulant (1D, size $M \ge 2(D-1)$) or BCCB (2D, size $M_1 \times M_2$) matrix $C = F^* \operatorname{diag}(\lambda) F$, automatically doubling $M$ until $\min_k \lambda(k) > 0$ (Dietrich–Newsam / Wood–Chan exact embedding).
- Using an **exact orthogonal real Fourier packing** $Q : \mathbb{R}^M \leftrightarrow \operatorname{rfft}(\mathbb{R}^M)$ (`norm="ortho"`):
  - **Forward map** ($w \sim \mathcal{N}(0, I_M) \mapsto f \in \mathbb{R}^D$): $f(w) = P\,\operatorname{irfft}(\sqrt{\lambda} \odot Q^{-1} w)$ — **1 `irfft`**.
  - **Adjoint map** ($g_f = \nabla_f \log p(y \mid f) \mapsto \nabla_w$): $\nabla_w = Q(\sqrt{\lambda} \odot \operatorname{rfft}(P^\top g_f))$ — **1 `rfft`**.
  - Exact covariance identity: $\operatorname{Cov}(f) = P C^{1/2} (C^{1/2})^\top P^\top = P C P^\top = K$ to machine precision ($< 10^{-12}$), with zero periodic boundary bias.
- **Lattice-QCD Fourier Acceleration:** In packed Fourier coordinates $w$, the $k$-space mass matrix $M_w(k) = 1 + \frac{D}{M}\bar{h}_{\text{lik}}\lambda(k)$ is **strictly diagonal** — acting in $O(M)$ elementwise arithmetic with **zero extra FFTs** (on periodic embeddings $M = D$, $A^\top A$ is exactly diagonal and this corresponds identically in $f$-space to $M_f(k) = S(k)^{-1} + \bar{h}_{\text{lik}}$; on padded non-periodic embeddings $M > D$, $M_w(k)$ serves as a valid SPD Fourier-domain diagonal preconditioner).

### 2. Mandatory Negative Control Guard
`validate_uniform_grid_1d` / `validate_stationarity_1d` / `validate_uniform_grid_2d` check grid spacing uniformity (`rtol=1e-7`) and kernel shift-invariance before building any embedding. Irregular grids or non-stationary kernels (spatially varying variance or Gibbs varying lengthscale) raise `NonStationaryGridError` immediately. Bypassing this guard on a 64-point irregular 1D grid induces a **`27.6%` relative Frobenius covariance error**.

---

## Measured CPU Benchmark Results (`JAX_PLATFORMS=cpu OMP_NUM_THREADS=4`)

All runs include full **setup/factorization + warmup + sampling** wall time (`ESS/s = min_ess / total_sec`), 4 chains × 350 sampling draws (150 warmup, randomized $L \in [5, 15]$ leapfrog to eliminate harmonic U-turn resonance). Dense Cholesky at $D=4096$ was capped at `2 chains × 80 draws` (`dense_cap_2c_80s`) so its $O(D^3)+O(D^2)$ wall time could be measured honestly without stalling for minutes; at $D=16{,}384$, dense $K$ requires `2.15 GB` RAM and `~275 s` factorization alone.

### 1D Matérn-3/2 GP Scaling (Poisson LGCP & Bernoulli)

| Benchmark | $D$ | Method | Setup (ms) | Total (s) | $\widehat{R}_{\max}$ | `minESS` | `ESS/s` | `evals/ESS` | SWD vs Cholesky |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1d_matern32_poisson` | 64 | `unwhitened_diag_hmc` | 23.6 | 0.95 | 1.084 | 26.8 | 28.2 | 525.2 | — |
| `1d_matern32_poisson` | 64 | `cholesky_whitened_hmc` | 0.2 | 0.63 | 1.005 | 929.8 | **1487.0** | 15.1 | 0.0000 |
| `1d_matern32_poisson` | 64 | `circulant_whitened_hmc` | 0.2 | 1.78 | 1.004 | 1024.8 | 575.6 | 13.9 | 0.0352 |
| `1d_matern32_poisson` | 64 | `fourier_accel_hmc` | 0.3 | 1.54 | 1.006 | 610.0 | 395.1 | 23.3 | 0.0347 |
| `1d_matern32_poisson` | 256 | `unwhitened_diag_hmc` | 14.9 | 0.72 | 3.245 | 4.4 | 6.2 | 3161.8 | — |
| `1d_matern32_poisson` | 256 | `cholesky_whitened_hmc` | 180.6 | 1.04 | 1.002 | 968.0 | **927.5** | 14.5 | 0.0000 |
| `1d_matern32_poisson` | 256 | `circulant_whitened_hmc` | 0.2 | 1.48 | 1.005 | 950.2 | 641.5 | 14.7 | 0.0360 |
| `1d_matern32_poisson` | 256 | `fourier_accel_hmc` | 0.2 | 1.43 | 1.005 | 780.7 | 546.9 | 17.9 | 0.0373 |
| `1d_matern32_poisson` | 1024 | `unwhitened_diag_hmc` | 65.0 | 2.28 | 4.310 | 4.2 | 1.9 | 3332.9 | — |
| `1d_matern32_poisson` | 1024 | `cholesky_whitened_hmc` | 25.0 | 3.79 | 1.003 | 989.1 | 260.9 | 14.2 | — |
| `1d_matern32_poisson` | 1024 | `circulant_whitened_hmc` | 0.3 | 2.42 | 1.006 | 810.6 | 334.4 | 17.2 | — |
| `1d_matern32_poisson` | 1024 | `fourier_accel_hmc` | 0.2 | 2.40 | 1.001 | 897.0 | **373.2** | 15.6 | — |
| `1d_matern32_poisson` | 4096 | `cholesky_whitened_hmc` | 787.5 | 25.78 | 1.037 | 27.7 | 1.1 | 56.1 | — |
| `1d_matern32_poisson` | 4096 | `circulant_whitened_hmc` | 0.2 | 4.30 | 1.007 | 798.6 | **185.6** | 17.4 | — |
| `1d_matern32_poisson` | 4096 | `fourier_accel_hmc` | 0.3 | 4.32 | 1.012 | 266.6 | 61.7 | 52.0 | — |
| `1d_matern32_poisson` | 16384 | `circulant_whitened_hmc` | 0.3 | 16.70 | 1.009 | 677.0 | **40.5** | 20.8 | — |
| `1d_matern32_poisson` | 16384 | `fourier_accel_hmc` | 0.7 | 18.89 | 1.025 | 153.3 | 8.1 | 91.8 | — |
| `1d_matern32_bernoulli` | 1024 | `cholesky_whitened_hmc` | 33.5 | 5.47 | 1.004 | 794.6 | 145.3 | 17.7 | — |
| `1d_matern32_bernoulli` | 1024 | `circulant_whitened_hmc` | 0.2 | 2.44 | 1.008 | 550.8 | 225.7 | 25.4 | — |
| `1d_matern32_bernoulli` | 1024 | `fourier_accel_hmc` | 0.2 | 2.38 | 1.001 | 618.2 | **259.3** | 22.6 | — |
| `1d_matern32_bernoulli` | 4096 | `cholesky_whitened_hmc` | 532.8 | 24.09 | 1.115 | 11.4 | 0.5 | 136.9 | — |
| `1d_matern32_bernoulli` | 4096 | `circulant_whitened_hmc` | 0.3 | 5.80 | 1.010 | 496.2 | **85.6** | 28.0 | — |
| `1d_matern32_bernoulli` | 16384 | `circulant_whitened_hmc` | 0.4 | 24.49 | 1.042 | 54.6 | **2.2** | 257.7 | — |

### 2D Log-Gaussian Cox Process (LGCP, Matérn-3/2)

| Grid ($D$) | Method | Setup (ms) | Total (s) | $\widehat{R}_{\max}$ | `minESS` | `ESS/s` | `evals/ESS` | SWD vs Cholesky |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $8\times8$ (64) | `cholesky_whitened_hmc` | 0.3 | 0.37 | 1.005 | 738.8 | **1984.1** | 19.1 | 0.0000 |
| $8\times8$ (64) | `circulant_whitened_hmc` | 0.2 | 2.87 | 1.003 | 1079.4 | 375.6 | 13.0 | 0.0357 |
| $16\times16$ (256) | `cholesky_whitened_hmc` | 2.4 | 0.78 | 1.005 | 1087.9 | **1397.3** | 12.9 | 0.0000 |
| $16\times16$ (256) | `circulant_whitened_hmc` | 0.3 | 2.31 | 1.006 | 1081.1 | 469.0 | 13.0 | 0.0358 |
| $32\times32$ (1024) | `unwhitened_diag_hmc` | 88.4 | 2.07 | 2.616 | 4.8 | 2.3 | 2916.0 | — |
| $32\times32$ (1024) | `cholesky_whitened_hmc` | 50.6 | 2.95 | 1.006 | 872.6 | **295.4** | 16.1 | — |
| $32\times32$ (1024) | `circulant_whitened_hmc` | 0.3 | 4.31 | 1.006 | 519.9 | 120.5 | 26.9 | — |
| $32\times32$ (1024) | `fourier_accel_hmc` | 0.4 | 5.41 | 1.008 | 937.4 | 173.3 | 14.9 | — |
| $64\times64$ (4096) | `cholesky_whitened_hmc` | 1263.7 | 24.85 | 1.116 | 10.6 | 0.4 | 146.2 | — |
| $64\times64$ (4096) | `circulant_whitened_hmc` | 1.4 | 24.26 | 1.016 | 369.9 | **15.2** | 37.9 | — |
| $64\times64$ (4096) | `fourier_accel_hmc` | 1.7 | 25.21 | 1.025 | 301.5 | 12.0 | 46.5 | — |

### High-Likelihood-Curvature Ablation ($D=1024$, $\bar{h} \approx 5$)

| Regime | Method | Step Size | $\widehat{R}_{\max}$ | `minESS` | `medESS` | `ESS/s` | `evals/ESS` |
|---|---|---:|---:|---:|---:|---:|---:|
| Periodic Lattice ($M=D$) | `circulant_whitened_hmc` | 0.0258 | 1.130 | 19.1 | 97.9 | 13.0 | 736.7 |
| Periodic Lattice ($M=D$) | `fourier_accel_hmc` | **0.3148** | **1.008** | **627.9** | **1211.8** | **377.9** (**29.1×**) | **22.4** (**32.9×**) |
| Padded Toeplitz ($M=2D$) | `circulant_whitened_hmc` | 0.0277 | 1.115 | 20.5 | 115.2 | 7.9 | 681.0 |
| Padded Toeplitz ($M=2D$) | `fourier_accel_hmc` | **0.2551** | 1.049 | **44.0** | **1400.0** | **21.3** (**2.7×**) | **317.6** |

### Sub-Mechanisms 2 & 3 Feasibility Summary

- **Sub-Mechanism 2 (FFT $m$-fold Gamma sum convolution, `N_grid=2048`):**
  - $m=2$: `fft_convolution` `L1=1.58e-5` (`0.088 ms`) vs `gauss_legendre_64` `L1=2.01e-9` (`5.36 ms`) vs `mc_50k` `L1=5.78e-2` (`2.99 ms`).
  - $m=8$: `fft_convolution` `L1=6.30e-5` (`0.072 ms`) vs `mc_50k` `L1=8.07e-2` (`8.29 ms`).
  - $m=16$: `fft_convolution` `L1=1.26e-4` (**`0.069 ms`**) vs `mc_50k` `L1=9.60e-2` (`15.54 ms`).
- **Sub-Mechanism 3 (1D Collapsed Non-Gaussian Core — `KILL`):**
  - `bimodal_1d`: `gauss_legendre_64` `|logZ_err|=1.11e-15`, `0.016 ms` (`64` evals) vs `split_step_fft_1d` `|logZ_err|=6.44e-3`, `4.52 ms` (`1536` evals).
  - `log_gamma_1d`: `gauss_legendre_64` `|logZ_err|=1.91e-11`, `0.032 ms` (`64` evals) vs `split_step_fft_1d` `|logZ_err|=8.46e-5`, `7.01 ms` (`1536` evals).

## Reproducing

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  pytest -v projects/189_parameter_space_fft_hmc/test_parameter_space_fft_hmc.py

JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python projects/189_parameter_space_fft_hmc/benchmark.py
```
