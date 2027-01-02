# 190 · Newton-Basis Gaussian/Student-$t$ RBF Surrogates & Student-$t$ 3rd-Order Skewness Edgeworth (`harlequin#84`)

**Primary output representation:** `mcmc_stream` (DA-HMC / Stein ZV-CV) & `tractable_density` $\to$ `weighted_particles` (Skew-$t$ 3rd-Order Edgeworth IS/IMH)
**Exactness tier:** `T2` (exact detailed-balance Delayed-Acceptance HMC; strictly cross-fitted Stein ZV-CV; analytically normalized exact-sampling Skew-$t$ IS/IMH)

## Executive Verdicts (Ruthless Kill-or-Promote Summary)

| Sub-Mechanism | Verdict | Evidence Summary |
|---|---|---|
| **1 & 2A. Pazouki–Schaback Newton-Basis & Hermite–Newton Surrogates in Exact Delayed-Acceptance HMC (`DA-HMC`)** | **`PILOT`** *(strictly gated to $d \le 8$ expensive likelihoods; hard `KILL` for $d \ge 16$)* | Built at **zero extra target evaluations** from free HMC warmup $(\theta_i, \log \pi(\theta_i), \nabla \log \pi(\theta_i))$ pairs. On `NonlinearODETarget`: delivers **`7.9×–11.0×` fewer target evals/ESS** at $d \in \{2, 4\}$ (`s2_acc = 0.96–1.00`, zero sampling gradients!) and **`4.6×–4.8×`** at $d = 8$, beating Quadratic Laplace DA-HMC by **`+44%` ($d=4$) to `+80%` ($d=8$)** in `ESS/s@5ms`. **Exact Dimension Wall mapped at $d = 16$:** at $d=16$ Hermite–Newton (`2.50×`) already loses to 2 ms Quadratic Laplace (`2.99×`) while value-only Newton RBF collapses (`0.20×`); at $d \in \{32, 64\}$ Stage-2 acceptance crashes to `0.00–0.19` (**5×–20× worse than standard HMC**). |
| **2B. Pazouki–Schaback Newton-Basis RBF Zero-Variance Stein Control Variates (`newton_rbf_stein_cv`)** | **`KILL`** | Ruthlessly crushed at **every single dimension $d \in \{2, 4, 8, 16, 32, 64\}$** by simple degree-2 polynomial Stein ZV-CV (`poly_zv_cv`, Mira et al. 2013): cross-fitted VRF is **`5.7×–6.9×`** vs **`35.2×–81.1×`** at $d=2\text{--}8$, collapsing to **`1.21×`** vs **`20.6×`** at $d=64$ while costing $4\times\text{--}18\times$ more compute overhead. |
| **3. Student-$t$-Dominated 3rd-Order Skewness Taylor/Edgeworth Proposal (`skew_t_edgeworth`)** | **`PROMOTE`** *(unimodal skewed posteriors, self-gated by PSIS $\hat{k} < 0.7$; `KILL` / do not use on globally curved ridges/high-$d$ funnels)* | Exact Wang–Boyer–Genton skew-symmetric cubic-jet tilt on Student-$t_\nu$: analytically normalized ($\int q = 1$ verified $< 10^{-10}$), $O(1)$ rejection-free sampling, exact 3rd-order Taylor match at mode, and provable heavy-tail floor $\delta\,t_\nu \le q \le (2-\delta)t_\nu$ (eliminating the **`0.8%–42.6%`** negative-density failure of naive Gaussian Edgeworth). Consistently improves IS-ESS and IMH acceptance over Student-$t$ Laplace on **every skewed unimodal target**: **`+50%`** (`skew_normal_1d`: `86.6%` vs `57.7%`), **`+87%`** (`skew_normal_4d`: `37.9%` vs `20.3%`), **`+33%`** (`log_gamma_4d`: `67.4%` vs `50.8%`), **`+155%`** (`hier_funnel_2d`: `23.2%` vs `9.1%`), with valid Pareto $\hat{k} \le 0.61$. Honestly fails ($\hat{k} > 0.7$) alongside all local mode-based proposals on strongly curved `rosenbrock_2d/4d` and `hier_funnel_4d` because any skew-symmetric tilt has theoretical max density ratio $2\times$ over $t_\nu$. |

---

## Mathematical Formulations

### 1. Incremental Pazouki–Schaback RBF Newton Basis & Detrended Hermite–Newton Surrogate (`newton_rbf.py`)
- **Pazouki–Schaback Newton Basis:** Given centers $X_k$ and lower Cholesky $L_k L_k^\top = K_k + \eta I_k$, the basis $N_j(x) = \sum_{i=1}^j (L_k^{-1})_{j,i}\Phi(x, x_i)$ satisfies $N_j(x_m) = 0$ for all $m < j$ (verified $< 10^{-11}$) and $N_j(x_j) = P_{j-1}(x_j)$. Incremental addition updates only one row of $L$ and appends $c_{k+1} = (y_{k+1} - s_k(x_{k+1})) / P_k(x_{k+1})$ with zero disturbance to prior coefficients.
- **Detrended Hermite–Newton Surrogate:** Fits $\hat{\ell}(\theta) = q_0(\theta) + \hat{r}(u(\theta))$ in warmup-whitened coordinates $u = L^{-1}(\theta - \mu)$, where $q_0$ is the quadratic warmup Laplace trend and $\hat{r}$ solves the symmetric positive-definite $K(1+d) \times K(1+d)$ Hermite Gram system using both Gaussian and strictly SPD Student-$t$ / Rational Quadratic kernels $\phi(r^2) = (1 + r^2 / (\nu \ell^2))^{-(\nu+1)/2}$. Outside the warmup cloud, $\hat{r}(u) \to 0$ smoothly so quadratic tail confinement is preserved.
- **Exact Delayed-Acceptance HMC (`da_hmc_and_stein.py`):** Stage 1 integrates $L$ leapfrog steps on $\hat{\ell}$ (0 target calls); Stage 2 accepts with $\alpha_2 = \min(1, \exp((\ell(\theta') - \hat{\ell}(\theta')) - (\ell(\theta) - \hat{\ell}(\theta))))$ using **only 1 target `log_prob` call and 0 target gradients**, strictly satisfying detailed balance with respect to $\pi(\theta)$.

### 2. Student-$t$-Dominated 3rd-Order Skewness Taylor/Edgeworth Proposal (`skew_t_edgeworth.py`)
At the MAP $\hat{\theta}$ with curvature-matched Student-$t_\nu$ covariance $\Sigma_t = \frac{\nu + d}{\nu} H^{-1}$ and whitened exact 3rd-order Taylor cubic form $c_3(u) = \frac{1}{6} \sum_{i,j,k} T_{ijk} u_i u_j u_k$:
$$q_{\text{skew-}t}(u) = t_\nu(u; \Sigma_t)\cdot\Big[\delta + 2(1 - \delta)\,\sigma\!\Big(\frac{2\tau\,c_3(u)}{1 + \gamma \|u\|^2}\Big)\Big], \qquad \tau = \frac{1}{1 - \delta}.$$
Because $g(u) = c_3(u) / (1 + \gamma \|u\|^2)$ is strictly odd ($g(-u) = -g(u)$) and $t_\nu$ is even:
1. $\int_{\mathbb{R}^d} q_{\text{skew-}t}(u)\,du = 1$ **identically in all dimensions $d$** (no numerical normalization).
2. **Exact $O(1)$ rejection-free sampling:** draw $u \sim t_\nu(0, \Sigma_t)$ and negate $u \mapsto -u$ with probability $1 - [\frac{\delta}{2} + (1-\delta)\sigma(2\tau g(u))]$.
3. Matches $\log \pi(\theta)$ through **all 1st, 2nd, and 3rd derivatives** at the mode.
4. Strictly bounded by $\delta\,t_\nu(u) \le q_{\text{skew-}t}(u) \le (2 - \delta)t_\nu(u)$ everywhere (zero negative tails, finite IS variance whenever $t_\nu$ dominates $\pi$).

---

## Measured CPU Benchmark Results (`JAX_PLATFORMS=cpu OMP_NUM_THREADS=4`)

### 1. Dimension-Wall Mapping: Exact DA-HMC (`NonlinearODETarget`, strictly metered via `CountedTarget`)

| $d$ | Method | `s2_acc` | `ov_acc` | `minESS` | `evals/ESS` | Eval Gain vs HMC | `ESS/s @ 5ms/eval` | SWD vs HMC | Fit (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | `standard_hmc` | 1.00 | 0.93 | 1306.3 | 12.3 | 1.00× | 15.52 | 0.000 | 0.0 |
| 2 | `quad_laplace_da_hmc` | 0.91 | 0.86 | 983.9 | 1.5 | 8.03× | 114.46 | 0.107 | 4.3 |
| 2 | `value_newton_gauss_da_hmc` | 0.99 | 0.92 | 1018.8 | **1.5** | **8.42×** | **114.00** | 0.121 | 45.7 |
| 2 | `hermite_newton_gauss_da_hmc` | **1.00** | 0.92 | 949.3 | 1.6 | 7.86× | 102.27 | 0.138 | 12.3 |
| 4 | `standard_hmc` | 1.00 | 0.92 | 1042.8 | 15.3 | 1.00× | 12.15 | 0.000 | 0.0 |
| 4 | `quad_laplace_da_hmc` | 0.82 | 0.77 | 720.6 | 2.1 | 7.35× | 87.93 | 0.107 | 5.6 |
| 4 | `value_newton_gauss_da_hmc` | 0.94 | 0.87 | 948.0 | 1.6 | 9.86× | 111.04 | 0.106 | 13.4 |
| 4 | **`hermite_newton_gauss_da_hmc`** | **0.96** | **0.89** | **1057.7** | **1.4** | **10.96×** | **123.19** | 0.101 | 7.3 |
| 4 | `hermite_newton_t_da_hmc` | 0.93 | 0.85 | 975.9 | 1.5 | 10.21× | 115.53 | 0.090 | 10.5 |
| 8 | `standard_hmc` | 1.00 | 0.88 | 967.7 | 16.8 | 1.00× | 11.18 | 0.000 | 0.0 |
| 8 | `quad_laplace_da_hmc` | 0.68 | 0.62 | 207.4 | 7.1 | 2.37× | 26.16 | 0.119 | 1.9 |
| 8 | `value_newton_gauss_da_hmc` | 0.67 | 0.62 | **425.2** | **3.5** | **4.82×** | **49.76** | 0.109 | 13.8 |
| 8 | **`hermite_newton_gauss_da_hmc`** | **0.79** | **0.72** | 399.4 | 3.7 | **4.59×** | 47.82 | **0.097** | 9.7 |
| 8 | `hermite_newton_t_da_hmc` | 0.78 | 0.70 | 384.6 | 3.8 | 4.46× | 45.54 | 0.097 | 9.6 |
| **16** | `standard_hmc` | 1.00 | 0.86 | 1004.0 | 16.0 | 1.00× | 11.62 | 0.000 | 0.0 |
| **16** | **`quad_laplace_da_hmc`** *(RBF beaten!)* | 0.48 | 0.43 | 266.5 | **5.3** | **2.99×** | **34.37** | 0.145 | 2.0 |
| **16** | `value_newton_gauss_da_hmc` *(collapses)* | 0.46 | 0.42 | 17.9 | 80.9 | 0.20× | 2.20 | 0.178 | 7.7 |
| **16** | `hermite_newton_gauss_da_hmc` | 0.53 | 0.47 | 222.1 | 6.4 | 2.50× | 27.21 | 0.142 | 11.5 |
| **32** | **`standard_hmc`** *(wall hit!)* | 1.00 | 0.84 | 828.6 | **19.3** | **1.00×** | **9.50** | 0.000 | 0.0 |
| **32** | `quad_laplace_da_hmc` | 0.20 | 0.19 | 16.8 | 88.3 | 0.22× | 2.09 | 0.272 | 1.5 |
| **32** | `hermite_newton_gauss_da_hmc` | 0.06 | 0.06 | 6.1 | 240.6 | 0.08× | 0.73 | 0.432 | 13.3 |
| **32** | `hermite_newton_t_da_hmc` | 0.15 | 0.13 | 11.0 | 131.4 | 0.15× | 1.30 | 0.310 | 12.0 |
| **64** | **`standard_hmc`** | 1.00 | 0.87 | 1116.7 | **14.2** | **1.00×** | **13.00** | 0.000 | 0.0 |
| **64** | `quad_laplace_da_hmc` | 0.06 | 0.06 | 6.2 | 247.1 | 0.06× | 0.71 | 0.506 | 4.5 |
| **64** | `value_newton_gauss_da_hmc` *(frozen)* | 0.00 | 0.00 | 0.0 | `inf` | 0.00× | 0.00 | 0.972 | 26.9 |
| **64** | `hermite_newton_gauss_da_hmc` | 0.05 | 0.04 | 4.9 | 288.2 | 0.05× | 0.58 | 0.597 | 34.4 |

### 2. Dimension-Wall Mapping: Cross-Fitted Zero-Variance Stein Control Variates (`KILL` for RBF Stein CV)

| $d$ | `poly_zv_cv` VRF | `poly_zv_cv` Overhead | `newton_rbf_stein_cv` VRF | `newton_rbf_stein_cv` Overhead | Winner |
|---:|---:|---:|---:|---:|---|
| 2 | **35.20×** | 1.2 ms | 5.69× | 22.6 ms | `poly_zv_cv` (**6.2×** better) |
| 4 | **67.68×** | 0.9 ms | 6.85× | 3.8 ms | `poly_zv_cv` (**9.9×** better) |
| 8 | **81.13×** | 0.9 ms | 4.83× | 5.7 ms | `poly_zv_cv` (**16.8×** better) |
| 16 | **45.27×** | 1.3 ms | 4.41× | 9.7 ms | `poly_zv_cv` (**10.3×** better) |
| 32 | **25.57×** | 2.6 ms | 1.76× | 17.0 ms | `poly_zv_cv` (**14.5×** better) |
| 64 | **20.55×** | 5.8 ms | 1.21× | 27.5 ms | `poly_zv_cv` (**17.0×** better) |

### 3. Student-$t$-Dominated 3rd-Order Skewness Taylor/Edgeworth Proposal (Exact IS & IMH, $N_{\text{IS}}=8000, N_{\text{IMH}}=4000$)

| Target ($d$) | Naive Edgeworth Neg. Frac | Proposal | Pareto $\hat{k}$ | IS-ESS (%) | IMH Acc (%) | $|\log \hat{Z} - \log Z|$ | SWD |
|---|---:|---|---:|---:|---:|---:|---:|
| `skew_normal_1d` (1) | 17.7% | `gaussian_laplace` | 0.683 | 25.1% | 52.9% | 0.0493 | 0.2121 |
| `skew_normal_1d` (1) | 17.7% | `student_t_laplace` | -1.046 | 57.7% | 60.9% | 0.0056 | 0.0679 |
| `skew_normal_1d` (1) | 17.7% | **`skew_t_edgeworth`** | **-1.303** | **86.6%** | **84.9%** | 0.0069 | **0.0435** |
| `skew_normal_4d` (4) | 31.2% | `gaussian_laplace` | 0.697 | 0.6% | 9.0% | 0.0008 | 0.6064 |
| `skew_normal_4d` (4) | 31.2% | `student_t_laplace` | -0.340 | 20.3% | 23.0% | 0.0482 | 0.0734 |
| `skew_normal_4d` (4) | 31.2% | **`skew_t_edgeworth`** | **-0.206** | **37.9%** | **41.1%** | 0.0169 | **0.0655** |
| `log_gamma_1d` (1) | 0.8% | `gaussian_laplace` | 0.652 | 8.9% | 81.5% | 0.0270 | 0.1928 |
| `log_gamma_1d` (1) | 0.8% | `student_t_laplace` | -1.488 | 88.2% | 81.0% | 0.0027 | 0.0684 |
| `log_gamma_1d` (1) | 0.8% | **`skew_t_edgeworth`** | **-3.066** | **96.6%** | **93.1%** | **0.0002** | 0.0748 |
| `log_gamma_4d` (4) | 3.2% | `gaussian_laplace` | 0.804 | 7.9% | 50.8% | 0.0150 | 0.1692 |
| `log_gamma_4d` (4) | 3.2% | `student_t_laplace` | 0.146 | 50.8% | 45.0% | 0.0110 | 0.1218 |
| `log_gamma_4d` (4) | 3.2% | **`skew_t_edgeworth`** | **0.235** | **67.4%** | **60.9%** | **0.0006** | **0.0719** |
| `hier_funnel_2d` (2) | 7.5% | `gaussian_laplace` | 0.894 | 0.4% | 61.9% | 0.1582 | 0.8163 |
| `hier_funnel_2d` (2) | 7.5% | `student_t_laplace` | 0.655 | 9.1% | 51.2% | 0.0048 | 0.5766 |
| `hier_funnel_2d` (2) | 7.5% | **`skew_t_edgeworth`** | **0.608** | **23.2%** | **66.2%** | **0.0021** | **0.5246** |
| `rosenbrock_2d` (2) | 35.0% | `gaussian_laplace` | 0.748 | 2.0% | 29.0% | 0.4647 | 1.3957 |
| `rosenbrock_2d` (2) | 35.0% | `student_t_laplace` | 0.805 | 2.2% | 13.4% | 0.2251 | 0.8732 |
| `rosenbrock_2d` (2) | 35.0% | `skew_t_edgeworth` *(curved FAIL)* | 0.860 | 2.8% | 16.2% | 0.1587 | 1.0767 |
| `rosenbrock_4d` (4) | 42.6% | `skew_t_edgeworth` *(curved FAIL)* | 1.083 | 0.1% | 0.0% | 0.1104 | 2.8901 |
| `hier_funnel_4d` (4) | 18.6% | `skew_t_edgeworth` *(funnel FAIL)* | 0.966 | 0.4% | 13.1% | 0.0648 | 1.4184 |

## Reproducing

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  pytest -v projects/190_newton_rbf_surrogates/test_newton_rbf_surrogates.py

JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python projects/190_newton_rbf_surrogates/benchmark.py
```
