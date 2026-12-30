# 186 · GAA Surround-Gate / CFET 360° Tubular Bishop–Weyl Fermi-Coordinate Manifold Conditioning

**Exactness tier:** `T2` (strictly exact diffeomorphism on the injective tubular sheath + exact ambient Cartesian boundary kernel & involutive CFET cross-sheet swaps)

## Wild DNA Gene

Gate-All-Around (GAA) nanosheet transistors wrap a **360° surround-gate sheath** around a thin conducting channel, eliminating dead corners and maintaining uniform electrostatic control around the entire channel perimeter. Complementary FETs (CFET) vertically stack multiple nanosheet channels with cross-channel interconnects. Translating this to curved Bayesian ridges replaces brittle Cartesian proposals with a 360° tubular Fermi-coordinate sheath wrapped around the ridge spine $\gamma(t)$.

## Mathematical Formulation

### 1. 360° Bishop Parallel-Transport Frame $N(t)$
Given a smooth $C^2$ spine $\gamma : [t_{\min}, t_{\max}] \to \mathbb R^d$ with speed $v(t) = \|\gamma'(t)\|$ and unit tangent $T(t) = \gamma'(t)/v(t)$, the **Bishop (rotation-minimizing) orthonormal normal frame** $N(t) = [e_1(t), \dots, e_{d-1}(t)] \in \mathbb R^{d\times(d-1)}$ evolves via the parallel-transport ODE:
$$N'(t) = -T(t)\big(T'(t)^\top N(t)\big).$$
Closed-form in $d=2$; 8th-order Dormand–Prince `DOP853` dense output in $d \ge 3$ (zero Frenet–Serret inflection singularities and zero normal-to-normal torsion).

### 2. Exact Weyl Tube Jacobian (with Optional Radial Gate-Width Profile $s(t)$)
For the GAA tubular Fermi map $\Phi(t, z) = \gamma(t) + s(t)\,N(t) z$ (with Euclidean normal offset $r = s(t) z$):
$$\partial_t \Phi = v(t)\big(1 - \langle r, \kappa(t)\rangle\big) T(t) + s'(t) N(t) z, \qquad \partial_{z_j}\Phi = s(t) e_j(t),$$
where $\kappa(t) = N(t)^\top T'(t) / v(t) \in \mathbb R^{d-1}$ are the Bishop principal curvatures. Because $s'(t) N(t) z \in \mathrm{span}(N(t))$, it contributes zero to the determinant:
$$|\det J_\Phi(t, z)| = v(t)\,s(t)^{d-1}\,\big|1 - \langle r, \kappa(t)\rangle\big|.$$

### 3. Strictly `T2` Exact Tubular + Ambient + CFET Cross-Sheet MCMC
On the globally injective sheath $\mathcal U_{\mathrm{inj}} = \{(t, z) : \|r\| < \tau_{\mathrm{reach}}, \; 1 - \langle r, \kappa(t)\rangle > 0.08, \; \Phi^{-1}(\Phi(t, z)) = (t, z)\}$:
1. **Straightened Channel Move:** exact 1D Neal (2003) stepping-out + shrinkage slice sampling along $t \mid z$ (constructing the symmetric unclipped bracket `[L0, R0] = [x0 - u*w, L0 + w]` before stepping out and clipping only the sampling interval to `[lo, hi]`, preserving exact boundary invariance!) + radial 360° sheath moves in $z \mid t$ with finite-density guards.
2. **CFET Cross-Sheet Involutive Swap:** maps $(t, z)$ on sheet $m$ to $(t, z)$ on sheet $m'$ with exact Jacobian-corrected MH ratio $\frac{\tilde\pi(\Phi_{m'}(t,z))|\det J_{\Phi_{m'}}|}{\tilde\pi(\Phi_m(t,z))|\det J_{\Phi_m}|}$ (guarded against non-finite sheet densities).
3. **Ambient Cartesian MH Kernel:** guarantees exact exchange across $\partial\mathcal T$ and ergodicity on $\mathbb R^d \setminus \bigcup_m \mathcal T_m$ (zero truncation bias).

## Assumptions & Disclosure Notes
- **Ridge spine construction:** In the benchmarks below, the Banana cubic-spline spine (`from_spline_knots`) uses 27 knots placed on the true ridge, and the 8D curved tube / Funnel / CFET spines use the analytic manifold centerlines (and `s(t) = exp(0.5*t)` for Funnel). Applying GAA Weyl conditioning to an arbitrary black-box target requires a pilot ridge-tracing / principal-curve front end.
- **Evaluation accounting:** GAA slice/sheath MCMC uses only target `log_prob` evaluations (zero gradients), while the tuned Cartesian HMC baseline uses `grad_log_prob` evaluations; both raw per-sample ESS and **ESS per target evaluation** are reported below. (Note: widening the Cartesian HMC tuning grid to intermediate step sizes/lengths such as `eps=0.16–0.20, L=12–16` brings the 2D Banana `ESS/eval` gain from `5.12×` to `~3.3×`.)

## Inference Atlas Visual Notes

- **2D / 3D rendering:** Displays the curved spine $\gamma(t)$, translucent 360° tubular gate sheath boundary $\|r\| = \tau_{\mathrm{reach}}$ with normal cross-section ribs $N(t)$, and long-range straightened slice jumps gliding tip-to-tip along curved ridges (or jumping vertically between stacked CFET curved channels).
- **Atlas promotion fit:** Visually striking on curved 1D-manifold posteriors (Banana, Squiggle, Two Moons, Funnel), pending an automated principal-curve ridge finder for black-box multimodal targets.

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/186_gaa_cfet_weyl_tube/test_gaa_weyl_tube.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Weyl Tube Jacobian vs. 4th-order FD ($d=2$ and $d=8$) | pass | `max Bishop frame orth err=3.53e-14`, **`max FD Jacobian rel err=3.21e-12`** |
| `_slice_1d` Lower-Bound Invariance Regression (`TruncExp(1)` on `[0, 5]`) | pass | `mean=0.9765` (true `0.9661`), **`KS stat=0.0117, p=0.6413`** |
| Atlas 2D Banana vs. Tuned Cartesian HMC (`eps=0.12, L=30`) | pass | `mean_err=[0.014, 0.017]`, `var_err=[0.021, 0.152]`, `lag1_acf GAA=[0.092, 0.372]` vs HMC `[0.326, 0.525]`, `minESS=1644` vs `877`, **`ESS/eval=0.0384` (42,815 `lp`) vs `0.0075` (117,001 `grad`, `5.12×`)** |
| Atlas 2D Funnel ($s(t)=e^{t/2}$) | pass | `y_mean=-0.007`, `y_var=1.842` (true `1.823`), `lag1_acf=[0.432, 0.115]`, `ESS=[957, 1646]` |
| 8D Funnel ($d=8$, $s(t)=e^{t/2}$) | pass | `y_mean=+0.001`, `y_var=1.445` (true `1.440`), `lag1_acf_y=0.139`, `ESS_y=1337` |
| 8D Curved Nanosheet Tube vs. Tuned Cartesian HMC (`eps=0.14, L=20`) | pass | `max_mean_err=0.046`, `var_x0=2.359` (true `2.250`), `acf_x0=0.079` vs `0.298`, `ESS_x0=1599` vs `715`, **`ESS_x0/eval=0.0603` (26,515 `lp`) vs `0.0155` (45,993 `grad`, `3.89×`)** |
| CFET Double Curved Sheet (65/35 weights) | pass | **`top_share=0.649` (true `0.650`)**, `swap_acc=0.697`, `mean_err=0.024` |
