# 181 · LPP Tin-Droplet Pre-Pulse + Main-Pulse Two-Stage Diffeomorphic Pancaking

- **Exactness tier:** `T2` (strictly exact HMC on the frozen Stage-1 pullback $\tilde\pi(z)$, pushed back via $T_\psi$).
- **Wild DNA gene:** EUV 13.5 nm **Laser-Produced Plasma (LPP)** dual-pulse tin droplet preparation — a low-energy **pre-pulse** laser hits a dense spherical molten tin droplet (which would otherwise reflect or shadow the main beam) and flattens it into a thin, optically uniform **pancake** disk; then the high-energy **main-pulse** $\text{CO}_2$ laser vaporizes the frozen pancake cleanly with maximum conversion efficiency.
- **Files:** [`lpp_pancake.py`](lpp_pancake.py), [`test_lpp_pancake.py`](test_lpp_pancake.py).

## Mathematical Derivation

**Stage 1 (Pre-Pulse)** runs a **genuine non-oracle** short multi-chain HMC warmup pilot (`run_prepulse_pilot`, zero calls to `target.exact_sample`, with all Stage-1 gradient evaluations charged into `total_grads`) to fit a minimal, globally $C^\infty$-invertible two-layer pancake diffeomorphism $x = T_\psi(z) = (T_{\text{scale}} \circ T_{\text{radial}})(z)$, and **freezes $\psi$**:

1. **Radial Tail-Pancake Layer** $u = T_{\text{radial}}(z)$ (flattens heavy polynomial Student-$t$ tails into exponentially light log-concave tails):
   $$u = \frac{\sinh(\alpha r)}{\alpha r}\,z, \quad r = \|z\|_2, \qquad T_{\text{radial}}^{-1}(u) = \frac{\mathrm{arcsinh}(\alpha R)}{\alpha R}\,u, \quad R = \|u\|_2,$$
   $$\log|\det DT_{\text{radial}}(z)| = \log\cosh(\alpha r) + (d - 1)\log\!\left(\frac{\sinh(\alpha r)}{\alpha r}\right).$$
   Because $\sinh(\alpha r)/(\alpha r)$ is an even analytic function of $r$, $T_{\text{radial}}$ is $C^\infty$ at the origin with zero kink, exact closed-form inverse, and exact analytic VJP.

2. **Hierarchical Scale-Sheet Layer** $x = T_{\text{scale}}(u)$ (flattens Neal's Funnel's singular throat into a uniform isotropic sheet):
   $$x_{i^*} = m + s_0 u_{i^*}, \qquad x_{-i^*} = \mu_{-i^*} + \exp\!\big(\phi(\beta u_{i^*})\big) \odot (L_{\text{sub}} u_{-i^*}), \qquad \phi(w) = c\tanh(w/c),$$
   $$\log|\det DT_{\text{scale}}(u)| = \log s_0 + \sum_{j=1}^{d-1} \log(L_{\text{sub}})_{jj} + \sum_{j=1}^{d-1} \phi(\beta_j u_{i^*}),$$
   where the scale-driver coordinate $i^*$ is auto-detected from pilot log-variance correlation and gated by an affine-vs-scale pullback NLL + driver-symmetry test. When scale coupling is inactive ($\beta = 0$), the fallback applies a block-diagonal affine whitening (scalar on `driver_idx` plus lower-triangular Cholesky on `fiber_idx`, dropping cross-covariance between `driver_idx` and `fiber_idx`). The radial parameter $\alpha \ge 0$ is fitted by 1D Brent MLE gated against a free-scale isotropic Gaussian baseline.

**Stage 2 (Main-Pulse)** freezes $\psi$ and runs exact Velocity-Verlet HMC (with warmup-only dual-averaging and trajectory-length jitter) on the flattened pullback target

$$\log\tilde\pi(z) = \log\pi(T_\psi(z)) + \log|\det DT_\psi(z)|,$$

pushing all post-warmup draws back via $x = T_\psi(z)$.

## Inference Atlas Visual Notes

- **Visual signature:** Side-by-side phase-space visualization of the raw Funnel / Student-$t$ target versus the Stage-1 pancaked sheet $\tilde\pi(z) \approx \mathcal{N}(0, I)$ shows the singular throat and heavy radial spikes flattened into a clean, near-circular disk where HMC glides smoothly.
- **Fair non-oracle budget accounting:** All benchmark comparisons below use the non-oracle Stage-1 HMC pilot (`pilot_x=None`), charge every Stage-1 pilot gradient evaluation directly into `total_grads`, and compare `ESS/grad` (including finite-variance **`log‖x‖` radial ESS** for heavy-tailed Student-$t$ where $\mathrm{Var}(x_j) = \infty$ at $\nu = 2$) against Raw HMC given a matched total gradient budget.

## Measured Benchmark Summary

Measured results from `pytest -q -s harlequin/projects/181_lpp_prepulse_pancake/test_lpp_pancake.py` (`4 passed`; **non-oracle Stage-1 pilot** charged into `total_grads`):

| Benchmark | LPP Pancake Parameters | LPP Metric (Grads) | Raw HMC Metric (Grads) | Total-Budget Gain | LPP Acc / Div | Moment / Tail Recovery |
|---|---|---|---|---:|---|---|
| Exact Inverse / FD Jac / Grad (2D & 10D) | Composed `T_scale o T_radial` | — | — | — | — | inv $<10^{-12}$, logdet $<10^{-10}$, grad $<10^{-8}$ |
| Neal's Funnel 2D ($\sigma_v = 3$) | `driver=0, beta=0.99, alpha=0` | `minESS=780` (`15,415` g) | `minESS=16` (`15,318` g) | **47.5×** `minESS/g` | `0.876` / `0.0070` (raw `0.2181`) | $v = +0.07 \pm 2.86$ (truth $0 \pm 3$; raw $-0.90 \pm 2.88$) |
| Neal's Funnel 10D ($\sigma_v = 3$) | `driver=0, beta=1.07, alpha=0` | `minESS=260` (`15,419` g) | `minESS=10` (`15,213` g) | **25.8×** `minESS/g` | `0.858` / `0.0025` | $v = +0.42 \pm 2.71$ (truth $0 \pm 3$; raw $+0.49 \pm 2.43$) |
| Student-$t$ 2D ($\nu = 2.0, \rho = 0.5$) | `alpha=0.892` | `logR_ESS=753` (`18,499` g) | `logR_ESS=506` (`18,535` g) | **1.49×** `logR_ESS/g` | `0.913` / **`0.0000`** | `q95_r = 5.71` (ref `6.27`; raw `5.12`) |
| Student-$t$ 10D ($\nu = 2.5, \rho = 0.5$) | `alpha=0.412` | `logR_ESS=347` (`18,458` g) | `logR_ESS=136` (`18,395` g) | **2.54×** `logR_ESS/g` | `0.836` / **`0.0000`** | `q95_r = 11.97` (ref `10.88`; `minESS=1,737` vs `209`) |
| Banana 2D (`b=0.20`) | Non-oracle frozen $T_\psi$ | `minESS=679, logR=1,950` | — | — | `0.981` / `0.0016` | `mean=[-0.060, 0.016]`, `var=[3.254, 0.952]` (truth `[3.24, 1.042]`) |
