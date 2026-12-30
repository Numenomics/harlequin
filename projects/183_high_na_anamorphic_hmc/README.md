# 183 · High-NA (0.55) Anamorphic 4×/8× Rank-1 Directional Lens HMC

**Exactness tier:** `T2` (strictly MH-exact reversible r-RESPA Generalized Leapfrog with mandatory backward reversibility guard + exact Balance-Heuristic MIS half-field stitching)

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

### 2. Palindromic r-RESPA Generalized Leapfrog + Mandatory Reversibility Guard
Splitting $H(q, p) = U(q) + K(q, p)$ symmetrically as
$$\Psi(h) = \Phi_U(h/2) \circ \Big[\Phi_K^{\mathrm{GLF}}(h / m)\Big]^m \circ \Phi_U(h/2)$$
uses one forward target $\nabla U$ evaluation per outer step $h$ (FSAL). Because fixed-point solvers in implicit GLF can occasionally fail to invert cleanly along steep ridge tips, **`check_reversibility=True` is enforced by default** for every state-dependent metric: every forward trajectory is explicitly integrated backward from $(q', -p')$ and rejected if $\max(\|q_{\mathrm{back}} - q\|_\infty, \|p_{\mathrm{back}} + p\|_\infty) > 10^{-7}$, guaranteeing zero accepted irreversible moves and strict `T2` detailed balance (all backward-check gradient evaluations are counted honestly in `ESS/grad` below). For constant-axis lenses ($M_k$ fixed), explicit Sherman–Morrison leapfrog is algebraically reversible without fixed-point solves.

### 3. Stitched Half-Field Balance-Heuristic MIS
Partitions an elongated curved ridge into $K$ overlapping half-fields, each with its own fixed-axis rank-1 anamorphic lens $M_k = I + (\alpha - 1)\hat u_k \hat u_k^\top$, runs $O(d)$ explicit anamorphic HMC inside each half-field to fit local anisotropic Student-$t$ proposals $q_k$, and stitches all half-fields together with exact Veach–Guibas balance-heuristic MIS weights $w(x) = \tilde\pi(x) / \sum_k \frac{N_k}{N_{\mathrm{tot}}} q_k(x)$.

## Assumptions & Disclosure Notes
- **Analytic vs. pilot-fitted director field:** The multi-seed HMC benchmarks below use the analytic ridge normal `RidgeNormalDirectorField` (and `FunnelDirectorField` on Funnel); the black-box pilot-fitted `FittedLinearRidgeDirectorField` (affine-gauge weighted ridge regression from pilot scores) is verified separately (`cos > 0.90` against the true Banana normal).
- **Honest Funnel trade-off:** With `check_reversibility=True` (2× gradient overhead for the mandatory backward solve), state-dependent anamorphic HMC beats 3-seed grid-tuned isotropic HMC (`L in [8, 12, 16, 24]`) by **`2.12×`** on Banana 2D (`1.8×` vs `(0.20, L=12)`) and **`2.09×`** on the 10D Curved Ridge (using quarter-period `L=4, eps=0.55` vs tuned isotropic `(0.18, L=12)`), but **trails** tuned isotropic HMC on 2D moderate Funnel ($\sigma_y = 1.8$, **`0.41×`** vs `(0.20, L=24)`) where a rank-1 sigmoid lens along $x$ does not offset the 2× reversibility-check gradient cost.

## Inference Atlas Visual Notes

- **2D / 3D rendering:** Displays a rotating 4×/8× anamorphic lens reticle aligned to $\hat u(q)$ riding along each leapfrog trajectory (or overlapping half-field exposure frames on Banana / Four Modes).
- **Atlas promotion fit:** Clean $O(d)$ Riemannian HMC showcase, though visually closer to existing preconditioned HMC trajectories than the distinct primitives of `185` (conformal monolayer shells) and `187` (self-assembled droplets).

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/183_high_na_anamorphic_hmc/test_anamorphic_hmc.py` (`check_reversibility=True` on all benchmarks; isotropic HMC 3-seed grid-tuned over `(step_size, n_steps)` including `L=12`)

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Sherman–Morrison, $M^{1/2}$, $\det M = \alpha$ ($d=2, 8, 32$) | pass | machine precision ($< 10^{-12}$) |
| $\nabla_q K(q, p)$ vs. central FD (5 director fields, $d=2\text{--}10$) | pass | max error $< 10^{-8}$ |
| GLF Reversibility & Symplectic Volume ($|\det J| = 1$) | pass | reversibility error $< 10^{-11}$, $\|\det J - 1\| < 10^{-7}$ |
| Reversibility Guard Regression (Banana 2D, `check_reversibility=True`) | pass | `acc=0.825`, `rev_rejects=108`, **`max_accepted_rev_err=1.08e-10`** (zero irreversible accepts) |
| Atlas 2D Banana (3 seeds, `rev=True`) vs. 3-Seed Tuned Isotropic HMC (`0.20, L=16`) | pass | `mean_err=[0.045, 0.017]`, `var_err=[0.032, 0.007]`, `ESS/grad ana=0.0180` vs `tuned_iso=0.0085` (**`2.12×`**) |
| 2D Funnel ($\sigma_y=1.8$, 3 seeds, `rev=True`) vs. 3-Seed Tuned Isotropic HMC (`0.20, L=24`) | pass | `y_mean=+0.069`, `y_var=3.503` (true `3.240`), `ESS/grad ana=0.0050` vs `tuned_iso=0.0121` (**`0.41×`** — honest loss due to 2× rev-check cost) |
| 10D Curved Ridge (`d=10`, 4 seeds, `rev=True`, `L=4, eps=0.55`) vs. 3-Seed Tuned Isotropic HMC (`0.18, L=12`) | pass | `max_mean_err=0.043`, `var_x0=2.117` (true `2.250`), `ESS/grad ana=0.0349` vs `tuned_iso=0.0167` (**`2.09×`**) |
| Stitched Half-Field MIS — Banana (5 fields) | pass | `logZ=1.2153` (true `1.2581`, err `0.0427`), `ESS=1873` |
| Stitched Half-Field MIS — Four Modes (4 fields) | pass | `logZ=1.8423` (true `1.8379`, err `0.0045`), `ESS=3664` |
| Atlas 2D Ring (radial director field, `rev=True`) | pass | `acc=0.988`, `mean_err=0.071`, `var_err=0.059` |
