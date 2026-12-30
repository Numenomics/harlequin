# 187 · Directed Self-Assembly (DSA) Ohta–Kawasaki Block-Copolymer Microphase Hyperuniform QMC

**Exactness tier:** `T3` (raw self-assembled droplets) $\to$ `T2` (strictly MIS-exact stratified mixture)

## Wild DNA Gene

In semiconductor Directed Self-Assembly (DSA), lithography prints only a sparse set of **chemoepitaxy guiding pins** $g(x)$ (roughly 1 pin per 3–4 target features). Diblock copolymers (PS-b-PMMA) spin-coated over the pins spontaneously phase-separate by minimizing the **Ohta–Kawasaki nonlocal free energy**: short-range interfacial cohesion (pulling polymer domains into favorable energy basins) competes against long-range $(-\Delta)^{-1}$ Coulombic/screened chain-connectivity frustration (preventing macroscopic clumping). The equilibrium droplet lattice is **Class-I hyperuniform** ($S(k) \to 0$ as $k \to 0$), eliminating long-wavelength density fluctuations and acting as a self-organized quasi-Monte Carlo (QMC) quadrature crystal.

## Mathematical Formulation

### 1. Ohta–Kawasaki Nonlocal Droplet Free Energy (`T3`)
Given $K$ interacting droplet centers $C = \{c_i\}_{i=1}^K \subset \mathbb R^d$ and sparse guiding pins $\{p_m\}$:
$$\mathcal F_{\mathrm{OK}}(C) = \frac{1}{K}\sum_{i=1}^K \big[\beta_{\mathrm{coh}}\,U(c_i) + g(c_i)\big] + \frac{\alpha_{\mathrm{OK}}}{K^2}\sum_{1 \le i < j \le K} G_\kappa(\|c_i - c_j\|),$$
where $U(x) = -\log\tilde\pi(x)$, $g(x) = -\gamma_{\mathrm{pin}}\sum_m \exp(-\|x - p_m\|^2/(2\sigma_{\mathrm{pin}}^2))$, and $G_\kappa(r)$ is the Green's function of $(-\Delta + \kappa^2)^{-1}$:
- $d = 2$, $\kappa = 0$: exact 2D Coulombic kernel $G_0(r) = -\frac12\log(r^2 + \epsilon^2)$;
- $d \ge 3$: screened Coulombic kernel $G_\kappa(r) = (r^2 + \epsilon^2)^{-(d-2)/2} e^{-\kappa r} / (d - 2)$.

By 2D Gauss's law, the long-range $1/r$ Coulombic pressure balances confining curvature $\nabla U$ at radius $R \approx \sqrt{\alpha_{\mathrm{OK}}/\beta_{\mathrm{coh}}}\,\sigma$, pushing excess droplets out of a single pinned mode into unpinned modes while suppressing low-$k$ structure factor fluctuations $S(k) = \frac{1}{K}|\sum_j e^{-i\mathbf k\cdot c_j}|^2 \to 0$.

### 2. Elevation to Strictly Exact Stratified Balance-Heuristic MIS (`T2`)
Each relaxed droplet $c_i$ is equipped with a nearest-neighbor-adapted local covariance $\Sigma_i$ ($q_i(x) = \mathcal N(x \mid c_i, \Sigma_i)$), augmented by a single heavy-tailed Student-$t$ defensive background component $q_0(x)$. Drawing $m$ stratified antithetic samples per droplet ($N_i = m$, $N_0 = m_0$, $N_{\mathrm{tot}} = Km + m_0$) and applying exact Veach–Guibas balance-heuristic MIS weights:
$$w(x) = \frac{\tilde\pi(x)}{\sum_{r=0}^K \frac{N_r}{N_{\mathrm{tot}}}\,q_r(x)}, \qquad \hat Z = \frac{1}{N_{\mathrm{tot}}}\sum_{j=1}^{N_{\mathrm{tot}}} w(x_j)$$
guarantees strict unbiasedness $\mathbb E[\hat Z] = Z$ (`T2`) with dramatic variance reduction over both i.i.d. IS and naive GMM seeding.

## Inference Atlas Visual Notes

- **2D / 3D visual storytelling:** **Top-tier candidate for live Inference Atlas promotion.** Watching $K$ microphase droplets spontaneously self-assemble from sparse guiding pins into a shimmering hexagonal/hyperuniform crystal conforming to Banana crescents, Funnel throats, and disconnected Four Modes — and then lighting up via stratified MIS weights — creates an unmistakably distinct, physically legible visual rhythm (complementary to SVGD and Laguerre SDOT, yet strictly `T2` exact after the MIS phase!).
- **Implementation footprint:** Pure L-BFGS / damped gradient relaxation ($O(K^2 d)$ with $K \approx 24\text{--}40$ is microsecond-fast in Rust/WASM!) followed by exact stratified MIS scoring.

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/187_dsa_ohta_kawasaki_qmc/test_dsa_ohta_kawasaki_qmc.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Ohta–Kawasaki Gradient FD Check (2D & 6D, $\kappa=0, 0.2, 0.3$) | pass | max error $< 10^{-7}$ across all targets |
| Class-I Hyperuniformity (2D periodic $(-\Delta)^{-1}$ box, $N=64$) | pass | **`lowest-k S_OK=0.00000, S_OK[:3]=[0.0, 0.0, 0.0]`** vs `S_iid[:3]=[1.092, 0.9589, 1.0502]`; spacing CV **`0.007`** vs i.i.d. `0.547` |
| Four Modes with **1 sparse guiding pin** (1 pin per 4 modes) | pass | **`4/4 modes covered`**, `logZ=1.8174` (true `1.8379`), `mean_err=0.0134`, `ESS=1381` |
| Atlas 2D Banana (`T2` MIS) | pass | `logZ=1.2807` (true `1.2581`, err `0.0226`), `max_mean_err=0.0162`, `ESS=1055` |
| Atlas 2D Funnel (`T2` MIS) | pass | `logZ=2.1289` (true `2.1380`, err `0.0091`), `max_mean_err=0.0156`, `ESS=2406` |
| 6D 3-Mode GMM (`d=6` sanity) | pass | `logZ=0.0053` (true `0.0000`, err `0.0053`), `max_mean_err=0.0663`, `ESS=2845` |
| Quadrature Variance Reduction — Four Modes (14 seeds) | pass | `RMSE(logZ)`: OK **`0.0264`** (`ESS=907`) vs Naive GMM `0.1214` (**`21.2×` var red**) vs i.i.d. IS `0.0652` (**`6.1×` var red**) |
| Quadrature Variance Reduction — Banana (14 seeds) | pass | `RMSE(logZ)`: OK **`0.0157`** (`ESS=1204`) vs Naive GMM `0.0480` (**`9.3×` var red**) vs i.i.d. IS `0.0726` (**`21.3×` var red**) |
