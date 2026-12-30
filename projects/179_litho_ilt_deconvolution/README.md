# 179 · Litho-ILT Adjoint / Richardson–Lucy Deconvolution Pre-Distortion IS

- **Exactness tier:** `T2` (strictly IS/IMH-exact once the pre-distorted photomask $M^*$ is frozen).
- **Wild DNA gene:** Optical **Inverse Lithography Technology (ILT)** — rather than projecting the target shape directly through a blurry diffraction Point-Spread Function (PSF) $K$ (which rounds corners, widens narrow ridges, and smears multimodal gaps), ILT solves the inverse deconvolution problem $K * M^* \approx \pi$ to synthesize a **pre-distorted curvilinear photomask** $M^*$ (with corner serifs, inward-contracted cores, and SRAF assist peaks) so that the blurred proposal prints razor-sharp onto $\pi$.
- **Files:** [`litho_ilt.py`](litho_ilt.py), [`test_litho_ilt.py`](test_litho_ilt.py).

## Mathematical Derivation

Given a fixed blurry forward convolution kernel $K(x - y)$ (elliptical/isotropic Gaussian or heavy-tailed Student-$t$ PSF with covariance $\Sigma_K$), a naive KDE / pilot Gaussian mixture places uniform mask sites directly at pilot draws $\hat\pi = \frac{1}{M}\sum_{m=1}^M \delta_{y_m}$, inflating proposal covariance to $\mathrm{Cov}(\pi) + \Sigma_K$.

Litho-ILT parameterizes a discrete photomask $M = \sum_{m=1}^M \alpha_m \delta_{y_m}$ ($\alpha \in \Delta^{M-1}$) and mixes its blurred aerial image with a heavy-tailed defensive Student-$t$ cover $q_0(x)$:

$$q(x) = (1 - \epsilon)\sum_{m=1}^M \alpha_m K(x - y_m) + \epsilon\,q_0(x).$$

Minimizing forward KL divergence $\mathrm{KL}(\pi \| q)$ over $(\alpha, Y)$ on pilot probes $\{x_n, t_n\}_{n=1}^N$ ($\sum_n t_n = 1$) alternates two exact monotone updates:

1. **Multiplicative Richardson–Lucy Deconvolution** on mask weights $\alpha_m$:
   $$R_{nm} = t_n \frac{(1 - \epsilon)\alpha_m K(x_n - y_m)}{q(x_n)}, \qquad \alpha_m^{\text{RL}} = \frac{\sum_{n=1}^N R_{nm}}{\sum_{j=1}^M \sum_{n=1}^N R_{nj}},$$
   strictly preserving $\alpha_m \ge 0$ and $\sum_m \alpha_m = 1$ at every step.
2. **Adjoint Mask-Geometry Pre-Distortion** on mask anchor positions $y_m$:
   - For Gaussian PSF $K$: exact adjoint fixed point $y_m^{\text{adj}} = \frac{\sum_n R_{nm} x_n}{\sum_n R_{nm}}$, pulling mask anchors inward to invert $+\Sigma_K$ variance inflation and sharpening curved ridges/throats.
   - For Student-$t$ PSF $K$: IRLS adjoint weighting by $(\nu + d)/(\nu + \|L_K^{-1}(x_n - y_m)\|^2)$.

Because each $K(\cdot - y_m)$ and $q_0$ integrates to $1$ analytically, $\int q(x)\,dx = 1$ identically and $q(x) > 0$ everywhere; exact IS weights $w(x) = \tilde\pi(x)/q(x)$ and IMH steps are strictly `T2` exact.

A discrete 2D grid Richardson–Lucy solver (`grid_richardson_lucy_ilt`) is also included to demonstrate literal corner-serif peak formation on a sharp square feature.

## Inference Atlas Visual Notes

- **Visual signature:** Side-by-side comparison of the **pre-distorted photomask $M^*$** (contracted cores, sharp curvilinear ridge backbone, 4.47× corner serifs on a square target) and the **printed aerial image $K * M^*$** (hugging the target contours tightly vs. the over-blurred naive KDE $K * \hat\pi$) is immediately intuitive and visually striking.
- **Benchmark protocol disclosure (oracle pilot):** In `build_naive_kde_and_ilt`, both ILT and the naive KDE baseline $K * \hat\pi$ are fitted on the **same oracle pilot draws** from `target.exact_sample` (`2,500` draws in 2D, `4,000` in 6D). This isolates deconvolution pre-distortion gain over naive KDE given a shared pilot cloud, rather than cold-start pilot discovery cost. Note also that the 4 evaluation seeds on each benchmark (including 6D curved ridge) share one frozen pilot/mask fit and measure IS Monte Carlo variance on that frozen proposal.
- **Methodological honesty:** ILT improves ESS (`1.19×`–`6.28×`) and cuts TV distance (`-35%` to `-84%`) across all tested geometries, and cuts 4-seed $\log Z$ RMSE strongly on all 2D benchmarks; on 6D curved ridge (4 seeds), ILT's $\log Z$ RMSE (`0.0183`) is comparable to KDE (`0.0141`) despite a `6.28×` ESS gain and `2.43×` TV drop, because occasional tail draws hitting the `eps=0.05` defensive cover dominate $\log Z$ variance.

## Measured Benchmark Summary

Measured results from `pytest -q -s harlequin/projects/179_litho_ilt_deconvolution/test_litho_ilt.py` (`4 passed`; 4-seed averages, shared oracle pilot):

| Benchmark | PSF Kernel | ILT ESS | Naive KDE ESS | ESS Gain | ILT TV | KDE TV | ILT $\log Z$ RMSE | KDE $\log Z$ RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2D Quadrature (Gaussian & Student-$t$) | Both | — | — | — | — | — | — | $\left|\int q - 1\right| < 10^{-8}$ (Gaussian) |
| 2D Grid Sharp Square (`psf=2.2 px`) | Gaussian | — | — | — | **0.1350** | 0.1575 | — | Corner serif **4.47×** center, **2.11×** edge |
| Banana 2D (4 seeds) | Gaussian | **0.707** | 0.440 | **1.61×** | **0.218** | 0.333 | **0.0039** | 0.0164 |
| Four Modes 2D (4 seeds) | Gaussian | **0.966** | 0.609 | **1.59×** | **0.051** | 0.315 | **0.0012** | 0.0095 |
| Neal's Funnel 2D (4 seeds) | Student-$t_6$ | **0.835** | 0.700 | **1.19×** | **0.117** | 0.208 | **0.0106** | 0.0196 |
| Curved Ridge 6D (`d=6`, 4 seeds) | Gaussian | **0.356** | 0.057 | **6.28×** | **0.234** | 0.569 | 0.0183 | **0.0141** |
