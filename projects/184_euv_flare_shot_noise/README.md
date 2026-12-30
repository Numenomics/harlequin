# 184 · EUV Flare-Halo Compensation & Control-Variate Poissonian Photon Shot-Noise MCMC

**Exactness tier:** `T2` (strictly exact importance sampling & pseudo-marginal MH) + calibrated LER contour diagnostic

## Wild DNA Gene

At 13.5 nm extreme-ultraviolet (EUV) wavelength, two coupled optical/quantum effects govern wafer imaging:
1. **Long-range mirror flare:** sub-nanometer multilayer roughness scatters energy into a power-law halo far outside the feature core. In Bayesian importance sampling, neglecting a power-law halo yields unbounded weights and infinite estimator variance on heavy-tailed posteriors.
2. **Poissonian photon shot noise & Line-Edge Roughness (LER):** each 92 eV EUV photon carries 14× the energy of a 193 nm ArF photon, so finite photon counts create Poissonian noise whose positional boundary jitter scales inversely with Image Log-Slope times square root of effective photon count: $\mathrm{LER}(x) \propto (\mathrm{ILS}(x)\sqrt{N_{\mathrm{eff}}})^{-1}$.

## Mathematical Formulation

### (a) Power-Law Flare-Halo Defensive Mixture IS (`FlareDefensiveIS`)
Decomposes the proposal into a localized Gaussian (or GMM) core and a heavy-tailed multivariate Student-$t_\nu$ power-law flare halo:
$$q_{\mathrm{def}}(x) = (1 - \epsilon_{\mathrm{flare}})\,q_{\mathrm{core}}(x) + \epsilon_{\mathrm{flare}}\,q_{\mathrm{flare}}(x).$$
By Owen & Zhou's defensive mixture theorem, whenever $\tilde\pi(x)/q_{\mathrm{flare}}(x)$ is bounded, the importance weight $w(x) = \tilde\pi(x)/q_{\mathrm{def}}(x)$ is uniformly bounded, guaranteeing finite variance and exact unbiasedness $\mathbb E[\hat Z] = Z$ (`T2`).

### (b) Exact Control-Variate Poissonian Photon Estimator & Pseudo-Marginal MH
For an $N$-observation plate target $\log\pi(\theta) = \log p_0(\theta) + \sum_{i=1}^N \ell_i(\theta)$ (Bayesian logistic regression, $N = 500$), expand around the MAP $\theta^*$ with a second-order Taylor control variate $\hat\ell_i(\theta)$ whose sum $S_{\mathrm{cv}}(\theta) = \sum_{i=1}^N \hat\ell_i(\theta)$ is evaluated in $O(d^2)$ independent of $N$. Since $|\phi'''(z)| = |\sigma(z)(1-\sigma(z))(1-2\sigma(z))| \le \frac{1}{6\sqrt{3}}$, the exact Lagrange remainder obeys:
$$|r_i(\theta)| = |\ell_i(\theta) - \hat\ell_i(\theta)| \le \frac{1}{36\sqrt{3}}\,\|x_i\|^3 \|\theta - \theta^*\|^3 =: m_i(\theta).$$
Using importance-thinned photon draws $K \sim \mathrm{Poisson}(\lambda)$ and $I_j \stackrel{\mathrm{i.i.d.}}{\sim} p_i = \|x_i\|^3 / \sum_m \|x_m\|^3$ with $\Delta_i(\theta) = r_i(\theta) + m_i(\theta) \ge 0$ and $B(\theta) = \sum_i m_i(\theta)$:
$$\hat L(\theta) = \exp\!\big(S_{\mathrm{cv}}(\theta) - B(\theta) + \lambda\big) \prod_{j=1}^K \frac{\Delta_{I_j}(\theta)}{\lambda\,p_{I_j}}.$$
This estimator is **strictly nonnegative** ($\hat L(\theta) \ge 0$) and **strictly unbiased** ($\mathbb E[\hat L(\theta)\mid\theta] = L(\theta)$ identically), touching only $O(1)$ data points per step and powering strictly `T2` exact Pseudo-Marginal MH (Andrieu & Roberts 2009).

### (c) Local Image Log-Slope ($\mathrm{ILS}\sqrt{N_{\mathrm{eff}}}$) LER Diagnostic Map
Computes exact $\mathrm{ILS}(x) = \|\nabla\log\pi(x)\|$ and local effective photon density $n_{\mathrm{eff}}(x) = N_{\mathrm{eff}}\sum_i w_i K_h(x - x_i)$ to predict normal contour-edge uncertainty $\mathrm{LER}(x) = (\mathrm{ILS}(x)\sqrt{n_{\mathrm{eff}}(x)})^{-1}$.

## Inference Atlas Visual Notes

- **2D / 3D overlay:** Flare-halo proposals render naturally as dual translucent ellipses (sharp core + broad power-law halo), while the LER diagnostic provides a direct contour-jitter heatband around the 50%/80%/95% HPD contours showing where finite-$N_{\mathrm{eff}}$ boundary estimates are crisp (high-ILS funnel throat wall) vs. blurred (low-ILS wide mouth).
- **Atlas promotion fit:** Strongest as a **diagnostic overlay** (LER contour uncertainty band) and a heavy-tail defensive IS baseline; pseudo-marginal subsampling is aimed primarily at large-$N$ plate posteriors ($N \ge 500$) rather than analytic 2D Atlas densities.

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/184_euv_flare_shot_noise/test_euv_flare_shot_noise.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Heavy-tail Student-$t_3$ (12 seeds, $N=3000$) | pass | pure Gauss `RMSE(logZ)=0.1346 (ESS=674)` vs Flare-Defensive **`RMSE(logZ)=0.0050 (ESS=2687)`** (27× lower RMSE, 4.0× ESS) |
| Atlas 2D Funnel Flare-Defensive IS | pass | `logZ=2.1319` (true `2.1380`), `mean=[-0.041, 0.002]`, `var=[2.289, 1.830]` (true `[2.487, 1.823]`) |
| Poisson Photon Estimator Unbiasedness (3 offsets, 4000 MC draws) | pass | `E[L_hat/L] = 1.00415±0.00550 (z=0.62–0.76)`, `1.00808±0.00471 (z=1.72)`, `1.00465±0.00607 (z=0.77)` with `0.24–0.72` data evals/500 |
| Pseudo-Marginal Logistic Plate ($N=500, d=2$) | pass | `acc=0.311`, `max\|mean_err\|/sd=0.089`, `max_rel_sd_err=0.020`, **`avg_data_touches=1.01/500 (493.2× savings)`** |
| Pseudo-Marginal Logistic Plate ($N=500, d=6$) | pass | `acc=0.281`, `max\|mean_err\|/sd=0.107`, `max_rel_sd_err=0.031`, **`avg_data_touches=8.41/500 (59.4× savings)`** |
| LER $1/\sqrt{N}$ Scaling (Four Modes, $N=400, 1600, 6400$) | pass | `LER=[0.0935, 0.0427, 0.0240]`, log-log **`slope=-0.491`** (theoretical `-0.500`) |
| LER Spatial Calibration (Funnel throat $\to$ mouth) | pass | `emp_LER=[0.0546, 0.0638, 0.1042, 0.1830]`, `pred_LER=[0.0561, 0.0904, 0.1632, 0.2298]`, **`corr=0.970`** |
