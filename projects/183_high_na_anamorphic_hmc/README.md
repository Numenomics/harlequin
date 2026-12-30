# 183 · High-NA (0.55) Anamorphic 4×/8× Rank-1 Directional Lens HMC

**Exactness tier:** `T2` (strictly MH-exact reversible r-RESPA Generalized Leapfrog + exact Balance-Heuristic MIS half-field stitching)

## Wild DNA Gene

High-NA (0.55) EUV lithography (ASML EXE:5000) introduces **anamorphic projection optics** with 4× demagnification horizontally and 8× demagnification vertically (aspect ratio $\alpha = (8/4)^2 = 4$, generalized here to adaptive ridge anisotropy $\alpha$) to prevent mask-side 3D shadowing. Because 8× vertical demagnification halves the scan field, elongated dies must be exposed as overlapping **half-fields stitched together** seamlessly. In Bayesian sampling, an elongated curved ridge needs heavy momentum mass *only* along its local stiff normal $\hat u(q)$ (8× demagnified step) while gliding freely along the remaining $d - 1$ tangential directions (4× step) in $O(d)$ linear algebra.

## Mathematical Formulation

### 1. Explicit $O(d)$ Rank-1 Directional Metric $M(q)$
For a smooth director field $w(q) \in \mathbb R^d$ (with $\|w(q)\| = 1$ for unit-norm ridge normals, or smoothly regularized $w(q) = n(q)/\sqrt{\|n(q)\|^2 + \delta^2}$ near critical points):
$$M(q) = I + (\alpha - 1)\,w(q) w(q)^\top.$$
By Sylvester's determinant identity and Sherman–Morrison, every Riemannian primitive is exact in $O(d)$:
$$\det M(q) = 1 + (\alpha - 1)\|w(q)\|^2 =: \gamma(q) \quad (\equiv \alpha \text{ when } \|w\|=1),$$
$$M(q)^{-1} = I - \beta(q)\,w(q) w(q)^\top, \qquad \beta(q) = \frac{\alpha - 1}{\gamma(q)}, \qquad M(q)^{1/2} = I + \frac{\sqrt{\gamma(q)} - 1}{\|w(q)\|^2} w(q) w(q)^\top.$$
The exact $O(d)$ coordinate gradient of the kinetic + volume potential $K(q, p) = \frac12\log\gamma(q) + \frac12 p^\top M(q)^{-1} p$ is:
$$\nabla_q K(q, p) = J_w(q)^\top\!\Big[\beta(q)\big(1 + \beta(q) a^2\big) w(q) - \beta(q) a\,p\Big], \qquad a = w(q)^\top p.$$

### 2. Palindromic r-RESPA Generalized Leapfrog (1 Target Gradient per Step)
Splitting $H(q, p) = U(q) + K(q, p)$ symmetrically as
$$\Psi(h) = \Phi_U(h/2) \circ \Big[\Phi_K^{\mathrm{GLF}}(h / m)\Big]^m \circ \Phi_U(h/2)$$
uses **exactly one** target $\nabla U$ evaluation per outer step $h$ (FSAL), while the $m$ cheap $O(d)$ implicit geodesic substeps converge to $10^{-12}$ with strict time-reversibility ($\Psi(-h)\circ\Psi(h) = I$ to $<10^{-11}$) and exact symplectic volume preservation ($|\det J| = 1$ to $<10^{-7}$), powering strictly `T2` MH-exact sampling. For constant-axis lenses ($M_k$ fixed), it collapses identically to explicit $O(d)$ Sherman–Morrison leapfrog.

### 3. Stitched Half-Field Balance-Heuristic MIS
Partitions an elongated curved ridge into $K$ overlapping half-fields, each with its own fixed-axis rank-1 anamorphic lens $M_k = I + (\alpha - 1)\hat u_k \hat u_k^\top$, runs $O(d)$ explicit anamorphic HMC inside each half-field to fit local anisotropic Student-$t$ proposals $q_k$, and stitches all half-fields together with exact Veach–Guibas balance-heuristic MIS weights $w(x) = \tilde\pi(x) / \sum_k \frac{N_k}{N_{\mathrm{tot}}} q_k(x)$ for zero-seam $\log Z$ and moment estimation.

## Inference Atlas Visual Notes

- **2D / 3D rendering:** Displays a rotating 4×/8× anamorphic lens reticle aligned to $\hat u(q)$ riding along each leapfrog trajectory (or overlapping half-field exposure frames on Banana / Four Modes), visibly contrasting long tangential leaps against tightly damped cross-ridge oscillations.
- **Atlas promotion fit:** Strong Riemannian HMC showcase with crisp $O(d)$ geometry, though visually closer to existing HMC/preconditioned-HMC trajectories than the fundamentally distinct visual primitives of `185` (conformal monolayer shells) and `187` (hyperuniform self-assembled droplets).

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/183_high_na_anamorphic_hmc/test_anamorphic_hmc.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Sherman–Morrison, $M^{1/2}$, $\det M = \alpha$ ($d=2, 8, 32$) | pass | machine precision ($< 10^{-12}$) |
| $\nabla_q K(q, p)$ vs. central FD (5 director fields, $d=2\text{--}10$) | pass | max error $< 10^{-8}$ |
| GLF Reversibility & Symplectic Volume ($|\det J| = 1$) | pass | reversibility error $< 10^{-11}$, $\|\det J - 1\| < 10^{-7}$ |
| Atlas 2D Banana vs. Isotropic HMC | pass | `acc=0.830`, `mean_err=[0.054, 0.069]`, `var_err=[0.108, 0.225]`, `ESS/grad ana=0.0295` vs `iso=0.0078` (**`3.79×`**) |
| 2D Funnel ($\sigma_y=1.8$) vs. Isotropic HMC | pass | `acc=0.980`, `y_mean=+0.022`, `y_var=3.063` (true `3.240`), `ESS/grad ana=0.0115` vs `iso=0.0022` (**`5.15×`**) |
| 10D Curved Ridge (`d=10`) vs. Isotropic HMC | pass | `acc=0.903`, `max_mean_err=0.049`, `var_x0=2.387` (true `2.250`), `ESS/grad ana=0.0391` vs `iso=0.0121` (**`3.24×`**) |
| Stitched Half-Field MIS — Banana (5 fields) | pass | `logZ=1.2155` (true `1.2581`, err `0.0426`), `ESS=1921` |
| Stitched Half-Field MIS — Four Modes (4 fields) | pass | `logZ=1.8423` (true `1.8379`, err `0.0045`), `ESS=3664` |
| Atlas 2D Ring (radial director field) | pass | `acc=0.990`, `mean_err=0.066`, `var_err=0.043` |
