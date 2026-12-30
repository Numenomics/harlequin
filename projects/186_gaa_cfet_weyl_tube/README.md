# 186 · GAA Surround-Gate / CFET 360° Tubular Bishop–Weyl Fermi-Coordinate Manifold Conditioning

**Exactness tier:** `T2` (strictly exact diffeomorphism on the injective tubular sheath + exact ambient Cartesian boundary kernel & involutive CFET cross-sheet swaps)

## Wild DNA Gene

Gate-All-Around (GAA) nanosheet transistors wrap a **360° surround-gate sheath** around a thin conducting channel, eliminating dead corners and maintaining uniform electrostatic control around the entire channel perimeter. Complementary FETs (CFET) vertically stack multiple nanosheet channels with cross-channel interconnects. Translating this to curved Bayesian ridges (Banana crescents, Funnel throats, and high-dimensional curved manifolds) replaces brittle Cartesian proposals with a 360° tubular Fermi-coordinate sheath wrapped around the ridge spine $\gamma(t)$.

## Mathematical Formulation

### 1. 360° Bishop Parallel-Transport Frame $N(t)$
Given a smooth $C^2$ spine $\gamma : [t_{\min}, t_{\max}] \to \mathbb R^d$ (analytic or cubic-spline fitted) with speed $v(t) = \|\gamma'(t)\|$ and unit tangent $T(t) = \gamma'(t)/v(t)$, the **Bishop (rotation-minimizing) orthonormal normal frame** $N(t) = [e_1(t), \dots, e_{d-1}(t)] \in \mathbb R^{d\times(d-1)}$ evolves via the parallel-transport ODE:
$$N'(t) = -T(t)\big(T'(t)^\top N(t)\big).$$
Unlike Frenet–Serret, the Bishop frame has **no inflection-point singularities** ($\kappa = 0$) and **zero normal-to-normal torsion** in $d \ge 3$ (closed-form in $d=2$; 8th-order Dormand–Prince `DOP853` dense output in $d \ge 3$).

### 2. Exact Weyl Tube Jacobian (with Optional Radial Gate-Width Profile $s(t)$)
For the GAA tubular Fermi map $\Phi(t, z) = \gamma(t) + s(t)\,N(t) z$ (with Euclidean normal offset $r = s(t) z$):
$$\partial_t \Phi = v(t)\big(1 - \langle r, \kappa(t)\rangle\big) T(t) + s'(t) N(t) z, \qquad \partial_{z_j}\Phi = s(t) e_j(t),$$
where $\kappa(t) = N(t)^\top T'(t) / v(t) \in \mathbb R^{d-1}$ are the Bishop principal curvatures. Because the $s'(t) N(t) z$ shear lies strictly in $\mathrm{span}(N(t))$, it contributes zero to the determinant, yielding the exact Weyl tube volume element:
$$|\det J_\Phi(t, z)| = v(t)\,s(t)^{d-1}\,\big|1 - \langle r, \kappa(t)\rangle\big|.$$

### 3. Strictly `T2` Exact Tubular + Ambient + CFET Cross-Sheet MCMC
On the globally injective sheath $\mathcal U_{\mathrm{inj}} = \{(t, z) : \|r\| < \tau_{\mathrm{reach}}, \; 1 - \langle r, \kappa(t)\rangle > 0, \; \Phi^{-1}(\Phi(t, z)) = (t, z)\}$:
1. **Straightened Channel Move:** 1D stepping-out slice sampling along $t \mid z$ + radial 360° sheath moves in $z \mid t$ targeting $\tilde\pi(\Phi(t, z)) |\det J_\Phi(t, z)| \mathbf 1_{\mathcal U_{\mathrm{inj}}}$.
2. **CFET Cross-Sheet Involutive Swap:** maps $(t, z)$ on sheet $m$ to $(t, z)$ on sheet $m'$ with exact Jacobian-corrected MH ratio $\frac{\tilde\pi(\Phi_{m'}(t,z))|\det J_{\Phi_{m'}}|}{\tilde\pi(\Phi_m(t,z))|\det J_{\Phi_m}|}$.
3. **Ambient Cartesian MH Kernel:** guarantees exact exchange across the sheath boundary $\partial\mathcal T$ and ergodicity on $\mathbb R^d \setminus \bigcup_m \mathcal T_m$ (zero truncation bias).

## Inference Atlas Visual Notes

- **2D / 3D rendering:** Displays the curved spine $\gamma(t)$, translucent 360° tubular gate sheath boundary $\|r\| = \tau_{\mathrm{reach}}$ with normal cross-section ribs $N(t)$, and dramatic long-range straightened slice jumps gliding effortlessly from tip to tip of the Banana crescent (or jumping vertically between stacked CFET curved channels).
- **Atlas promotion fit:** Visually striking on curved 1D-manifold posteriors (Banana, Squiggle, Two Moons, Funnel), though requires a ridge-spine discovery stage to generalize automatically to arbitrary multimodal/blob targets (like Four Modes or Moiré Lattice).

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/186_gaa_cfet_weyl_tube/test_gaa_weyl_tube.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Weyl Tube Jacobian vs. 4th-order FD ($d=2$ and $d=8$) | pass | `max Bishop frame orth err=3.53e-14`, **`max FD Jacobian rel err=3.21e-12`** |
| Atlas 2D Banana (spline spine) vs. Cartesian HMC | pass | `tube_frac=0.998`, `mean_err=[0.007, 0.012]`, `var_err=[0.077, 0.195]`, `lag1_acf GAA=[0.134, 0.343]` vs HMC `[0.746, 0.756]`, **`minESS GAA=1643 vs HMC=283` (5.8×)** |
| Atlas 2D Funnel ($s(t)=e^{t/2}$) | pass | `y_mean=-0.007`, `y_var=1.842` (true `1.823`), `lag1_acf=[0.432, 0.115]`, `ESS=[957, 1646]` |
| 8D Funnel ($d=8$, $s(t)=e^{t/2}$) | pass | `y_mean=+0.019`, `y_var=1.368` (true `1.440`), `lag1_acf_y=0.090`, `ESS_y=1959` |
| 8D Curved Nanosheet Tube vs. Cartesian HMC | pass | `tube_frac=1.000`, `max_mean_err=0.068`, `var_x0=2.353` (true `2.250`), `acf_x0 GAA=0.127` vs HMC `0.766`, **`ESS_x0 GAA=1550 vs HMC=196` (7.9×)** |
| CFET Double Curved Sheet (65/35 weights) | pass | **`top_share=0.645` (true `0.650`)**, `swap_acc=0.702`, `mean_err=0.013` |
