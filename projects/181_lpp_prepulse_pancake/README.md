# 181 · LPP Tin-Droplet Pre-Pulse + Main-Pulse Two-Stage Diffeomorphic Pancaking

- **Exactness tier:** `T2` (strictly exact HMC on the frozen Stage-1 pullback $\tilde\pi(z)$, pushed back via $T_\psi$).
- **Wild DNA gene:** EUV 13.5 nm **Laser-Produced Plasma (LPP)** dual-pulse tin droplet preparation — a low-energy **pre-pulse** laser hits a dense spherical molten tin droplet (which would otherwise reflect or shadow the main beam) and flattens it into a thin, optically uniform **pancake** disk; then the high-energy **main-pulse** $\text{CO}_2$ laser vaporizes the frozen pancake cleanly with maximum conversion efficiency.
- **Files:** [`lpp_pancake.py`](lpp_pancake.py), [`test_lpp_pancake.py`](test_lpp_pancake.py).

## Mathematical Derivation

**Stage 1 (Pre-Pulse)** runs a **genuine non-oracle** 4-chain HMC warmup pilot (`run_prepulse_pilot`, zero calls to `target.exact_sample`, with every Stage-1 gradient evaluation charged into `total_grads`) to fit a minimal, globally $C^\infty$-invertible two-layer pancake diffeomorphism $x = T_\psi(z) = (T_{\text{scale}} \circ T_{\text{radial}})(z)$, and **freezes $\psi$**:

1. **Radial Tail-Pancake Layer** $u = T_{\text{radial}}(z)$ (flattens heavy polynomial Student-$t$ tails into exponentially light log-concave tails):
   $$u = \frac{\sinh(\alpha r)}{\alpha r}\,z, \quad r = \|z\|_2, \qquad T_{\text{radial}}^{-1}(u) = \frac{\mathrm{arcsinh}(\alpha R)}{\alpha R}\,u, \quad R = \|u\|_2,$$
   $$\log|\det DT_{\text{radial}}(z)| = \log\cosh(\alpha r) + (d - 1)\log\!\left(\frac{\sinh(\alpha r)}{\alpha r}\right).$$
   Because $\sinh(\alpha r)/(\alpha r)$ is an even analytic function of $r$, $T_{\text{radial}}$ is $C^\infty$ at the origin with zero kink, exact closed-form inverse, and exact analytic VJP.

2. **Hierarchical Scale-Sheet Layer** $x = T_{\text{scale}}(u)$ (flattens Neal's Funnel's singular throat into a uniform isotropic sheet):
   $$x_{i^*} = m + s_0 u_{i^*}, \qquad x_{-i^*} = \mu_{-i^*} + \exp\!\big(\phi(\beta u_{i^*})\big) \odot (L_{\text{sub}} u_{-i^*}), \qquad \phi(w) = c\tanh(w/c),$$
   $$\log|\det DT_{\text{scale}}(u)| = \log s_0 + \sum_{j=1}^{d-1} \log(L_{\text{sub}})_{jj} + \sum_{j=1}^{d-1} \phi(\beta_j u_{i^*}),$$
   where the scale-driver coordinate $i^*$ is auto-detected from pilot log-variance correlation, each fiber slope $\beta_j$ is fitted by **exact strictly-convex profiled heteroscedastic Gaussian MLE** (with empirical-Bayes pooling across consistently signed fibers to suppress short-pilot noise), and activation is gated by an affine-vs-scale pullback NLL + driver-symmetry test. When scale coupling is inactive ($\beta = 0$), the fallback applies a block-diagonal affine whitening (scalar on `driver_idx` plus lower-triangular Cholesky on `fiber_idx`, dropping cross-covariance between `driver_idx` and `fiber_idx`). The radial parameter $\alpha \ge 0$ is fitted by 1D Brent MLE gated against a free-scale isotropic Gaussian baseline.

**Stage 2 (Main-Pulse)** freezes $\psi$ and runs exact Velocity-Verlet HMC (with warmup-only dual-averaging and trajectory-length jitter) on the flattened pullback target

$$\log\tilde\pi(z) = \log\pi(T_\psi(z)) + \log|\det DT_\psi(z)|,$$

pushing all post-warmup draws back via $x = T_\psi(z)$.

## Inference Atlas Visual Notes

- **Visual signature:** Side-by-side phase-space visualization of the raw Funnel / Student-$t$ target versus the Stage-1 pancaked sheet $\tilde\pi(z) \approx \mathcal{N}(0, I)$ shows the singular throat and heavy radial spikes flattened into a near-circular disk with markedly fewer HMC divergences (`0.0015–0.010` on 2D/10D Funnel vs. `0.218` raw on 2D Funnel).
- **Fair non-oracle budget & multi-seed reliability:** All benchmark comparisons below use the non-oracle 4-chain Stage-1 HMC pilot (`pilot_x=None`), charge every Stage-1 pilot gradient directly into `total_grads`, and compare `ESS/grad` (including finite-variance **`log‖x‖` radial ESS** for heavy-tailed Student-$t$ where $\mathrm{Var}(x_j) = \infty$ at $\nu = 2$) against Raw HMC at matched total gradient counts. Across a broader 80-seed sweep on 10D Funnel (`seeds 0..15, 100..115, 5000..5015, 6000..6031`), the profiled heteroscedastic MLE + 4-chain pilot passes the strict per-seed gate (`gain > 5×`, `div < 0.02`, `driver = 0`) on **70/80 seeds (87.5%)** with median `minESS/grad` gain `19×–37×`, and fails on **10/80 seeds (12.5%)** when the short Stage-1 HMC pilot undersamples the funnel throat or falls back to `beta = 0` (worst-case seed `6029`: `0.4×` gain, `12.5%` divergence; seed `6007`: `1.1×`, `3.6%` div; seed `5003`: `2.7×`, fallback `beta = 0`). The 4-seed pytest suite (`seeds 100..103`, 4/4 pass) is a fixed regression check rather than a 100% seed-reliability guarantee.

## Measured Benchmark Summary

Measured results from `pytest -q -s harlequin/projects/181_lpp_prepulse_pancake/test_lpp_pancake.py` (`4 passed`; **non-oracle 4-chain Stage-1 pilot** charged into `total_grads`):

| Benchmark | LPP Pancake Parameters | LPP Metric (Grads) | Raw HMC Metric (Grads) | Total-Budget Gain | LPP Acc / Div | Moment / Tail Recovery |
|---|---|---|---|---:|---|---|
| Exact Inverse / FD Jac / Grad (2D & 10D) | Composed `T_scale o T_radial` | — | — | — | — | inv $<10^{-12}$, logdet $<10^{-10}$, grad $<10^{-8}$ |
| Neal's Funnel 2D ($\sigma_v = 3$) | `driver=0, beta=1.06, alpha=0` | `minESS=933` (`15,316` g) | `minESS=16` (`15,318` g) | **57.2×** `minESS/g` | `0.848` / `0.0100` (raw `0.2181`) | $v = +0.20 \pm 2.87$ (truth $0 \pm 3$; raw $-0.90 \pm 2.88$) |
| Neal's Funnel 10D ($\sigma_v = 3$) | `driver=0, beta=0.74, alpha=0` | `minESS=256` (`15,403` g) | `minESS=10` (`15,213` g) | **25.5×** `minESS/g` | `0.947` / `0.0015` | $v = +0.27 \pm 2.87$ (truth $0 \pm 3$; raw $+0.49 \pm 2.43$) |
| Neal's Funnel 10D (fixed 4-seed regression) | 4 fixed seeds (`100..103`) | 4/4 win (`max_div=0.0037`) | Matched grads | **26.4×** med (`10.1×–54.8×`) | All `div < 0.004` | 80-seed sweep (`0..15, 100..115, 5000..5015, 6000..6031`): `70/80` (`87.5%`) pass, `10/80` (`12.5%`) fail (worst `0.4×`, `12.5%` div on seed `6029`) |
| Student-$t$ 2D ($\nu = 2.0, \rho = 0.5$) | `alpha=1.000` | `logR_ESS=736` (`18,507` g) | `logR_ESS=506` (`18,535` g) | **1.46×** `logR_ESS/g` | `0.925` / **`0.0000`** | `q95_r = 5.89` (ref `6.27`; raw `5.12`) |
| Student-$t$ 10D ($\nu = 2.5, \rho = 0.5$) | `alpha=0.413` | `logR_ESS=303` (`18,385` g) | `logR_ESS=136` (`18,395` g) | **2.23×** `logR_ESS/g` | `0.804` / **`0.0000`** | `q95_r = 11.96` (ref `10.88`; `minESS=1,090` vs `209`) |
| Banana 2D (`b=0.20`) | Non-oracle frozen $T_\psi$ | `minESS=748, logR=2,373` | — | — | `0.968` / `0.0026` | `mean=[0.027, -0.019]`, `var=[3.172, 0.923]` (truth `[3.24, 1.042]`) |
