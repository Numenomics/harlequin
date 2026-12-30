# 181 · LPP Tin-Droplet Pre-Pulse + Main-Pulse Two-Stage Diffeomorphic Pancaking

- **Exactness tier:** `T2` (strictly exact HMC on the frozen Stage-1 pullback $\tilde\pi(z)$, pushed back via $T_\psi$).
- **Wild DNA gene:** EUV 13.5 nm **Laser-Produced Plasma (LPP)** dual-pulse tin droplet preparation — a low-energy **pre-pulse** laser hits a dense spherical molten tin droplet (which would otherwise reflect or shadow the main beam) and flattens it into a thin, optically uniform **pancake** disk; then the high-energy **main-pulse** $\text{CO}_2$ laser vaporizes the frozen pancake cleanly with maximum conversion efficiency.
- **Files:** [`lpp_pancake.py`](lpp_pancake.py), [`test_lpp_pancake.py`](test_lpp_pancake.py).

## Mathematical Derivation

**Stage 1 (Pre-Pulse)** fits a minimal, globally $C^\infty$-invertible two-layer pancake diffeomorphism $x = T_\psi(z) = (T_{\text{scale}} \circ T_{\text{radial}})(z)$ from a cheap pilot cloud and **freezes $\psi$**:

1. **Radial Tail-Pancake Layer** $u = T_{\text{radial}}(z)$ (flattens heavy polynomial Student-$t$ tails into exponentially light log-concave tails):
   $$u = \frac{\sinh(\alpha r)}{\alpha r}\,z, \quad r = \|z\|_2, \qquad T_{\text{radial}}^{-1}(u) = \frac{\mathrm{arcsinh}(\alpha R)}{\alpha R}\,u, \quad R = \|u\|_2,$$
   $$\log|\det DT_{\text{radial}}(z)| = \log\cosh(\alpha r) + (d - 1)\log\!\left(\frac{\sinh(\alpha r)}{\alpha r}\right).$$
   Because $\sinh(\alpha r)/(\alpha r)$ is an even analytic function of $r$, $T_{\text{radial}}$ is $C^\infty$ at the origin with zero kink, exact closed-form inverse, and exact analytic VJP.

2. **Hierarchical Scale-Sheet Layer** $x = T_{\text{scale}}(u)$ (flattens Neal's Funnel's singular throat into a uniform isotropic sheet):
   $$x_{i^*} = m + s_0 u_{i^*}, \qquad x_{-i^*} = \mu_{-i^*} + \exp\!\big(\phi(\beta u_{i^*})\big) \odot (L_{\text{sub}} u_{-i^*}), \qquad \phi(w) = c\tanh(w/c),$$
   $$\log|\det DT_{\text{scale}}(u)| = \log s_0 + \sum_{j=1}^{d-1} \log(L_{\text{sub}})_{jj} + \sum_{j=1}^{d-1} \phi(\beta_j u_{i^*}),$$
   where the scale-driver coordinate $i^*$ is auto-detected from pilot log-variance correlation and gated by an affine-vs-scale pullback NLL + driver-symmetry test, and $\alpha \ge 0$ is fitted by 1D Brent MLE.

**Stage 2 (Main-Pulse)** freezes $\psi$ and runs exact Velocity-Verlet HMC (with warmup-only dual-averaging and trajectory-length jitter) on the flattened pullback target

$$\log\tilde\pi(z) = \log\pi(T_\psi(z)) + \log|\det DT_\psi(z)|,$$

pushing all post-warmup draws back via $x = T_\psi(z)$.

## Inference Atlas Visual Notes

- **Visual signature:** Side-by-side phase-space visualization of the raw Funnel / Student-$t$ target versus the Stage-1 pancaked sheet $\tilde\pi(z) \approx \mathcal{N}(0, I)$ shows the singular throat and heavy radial spikes flattened into a clean, near-circular disk where HMC glides with $\approx 0\%$ divergences.
- **Methodological strength:** Enormous ESS and accuracy gains on the hardest HMC pathologies — 20× on 2D Funnel, **75× on 10D Funnel**, and **5×–7.7×** on heavy-tailed 2D/10D Student-$t$ — with zero bias once Stage 1 is frozen.

## Measured Test Results

Verbatim output from `pytest -q -s harlequin/projects/181_lpp_prepulse_pancake/test_lpp_pancake.py` (`4 passed`):

| Benchmark | LPP Pancake Parameters | LPP minESS | Raw HMC minESS | Gain | LPP Acc / Div | Raw Acc / Div | Moment / Tail Recovery |
|---|---|---:|---:|---:|---|---|---|
| Exact Inverse / FD Jac / Grad (2D & 10D) | Composed `T_scale o T_radial` | — | — | — | — | — | inv $<10^{-12}$, logdet $<10^{-10}$, grad $<10^{-8}$ |
| Neal's Funnel 2D ($\sigma_v = 3$) | `driver=0, beta=1.43, alpha=0` | **1,031** | 51 | **20.2×** | `0.977` / **`0.0000`** | `0.766` / `0.0380` | $v = +0.02 \pm 2.96$ (truth $0 \pm 3$; raw $+0.54 \pm 2.48$) |
| Neal's Funnel 10D ($\sigma_v = 3$) | `driver=0, beta=1.53, alpha=0` | **979** | 13 | **75.3×** | `0.919` / **`0.0005`** | `0.910` / `0.0000` | $v = -0.02 \pm 2.87$ (truth $0 \pm 3$; raw $+0.52 \pm 2.23$) |
| Student-$t$ 2D ($\nu = 2.0, \rho = 0.5$) | `alpha=1.000` | **2,500** | 325 | **7.7×** | `0.931` / **`0.0000`** | `0.937` / `0.0000` | `q95_r = 5.75` (ref `6.27`) |
| Student-$t$ 10D ($\nu = 2.5, \rho = 0.5$) | `alpha=0.480` | **1,584** | 320 | **5.0×** | `0.821` / **`0.0000`** | `0.855` / `0.0000` | `q95_r = 12.53` (ref `10.88`) |
| Banana 2D (`b=0.25`) | Affine whitening (`beta=0`) | 137 | — | — | `0.954` / `0.0023` | — | `mean=[-0.124, -0.103]`, `var=[3.61, 1.61]` |
