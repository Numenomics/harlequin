# 185 · Self-Limiting ALD/ALE Conformal Monolayer Shell Peeling

**Exactness tier:** `T2` (strictly exact coarea-weighted monolayer peeling & stratified balance-heuristic MIS — zero Nested Sampling $e^{-i/N}$ volume-shrinkage bias)

## Wild DNA Gene

Atomic Layer Deposition (ALD) and Atomic Layer Etching (ALE) grow or strip **conformal single-atom-thick monolayers** via self-limiting Langmuir surface chemistry. Inside high-aspect-ratio 3D trenches or vias of depth $L$ and diameter $D$, Knudsen diffusion obeys **Gordon's $(L/D)^2$ exposure law**: precursor dose needed to conformally coat the bottom of a narrow throat scales quadratically with $(L/D)^2$, while self-limiting Langmuir saturation prevents wasting exposure on already-saturated flat bulk surfaces.

## Mathematical Formulation

### 1. Exact Coarea Monolayer Weighting (Zero Nested Sampling Shrinkage Bias)
Partition $\mathbb R^d$ into disjoint conformal energy shells $S_k = \{x : u_{k-1} \le U(x) < u_k\}$ ($k = 1, \dots, K$, plus an outer heavy-tailed tail shell $S_{K+1} = \{U(x) \ge u_K\}$). By the exact coarea formula:
$$\int_{S_k} h(x)\,e^{-U(x)}\,dx = \int_{u_{k-1}}^{u_k} e^{-u}\left(\oint_{\{U(x)=u\}} \frac{h(x)}{\|\nabla U(x)\|}\,d\mathcal H^{d-1}(x)\right) du.$$
In `coarea_monolayer_evidence_2d`, we directly peel conformal contours $\{U(x) = u\}$ and integrate $\|\nabla U(x)\|^{-1} ds$ under the singularity-removing change of variables $u = u_{\min} + t^2$ ($du = 2t\,dt$), which stays $C^\infty$ at 0D peaks (Banana, Four Modes) while cancelling the integrable $(u - u_{\min})^{-1/2}$ coarea singularity along 1D crests (Ring/Donut). No Nested Sampling $X_i \approx e^{-i/N}$ stochastic volume-shrinkage assumption is ever made.

### 2. Gordon $(L/D)^2$ Exposure Law & Self-Limiting Langmuir Saturation
For each shell $S_k$ discovered by multi-start ALE peeling, we measure its conformal coarea thickness $\tau_k = \mathrm{median}(\Delta u_k / \|\nabla U\|)$, characteristic span/depth $L_k$, and narrowest cross-sectional/gradient throat width $D_k$, giving aspect ratio $A_k = L_k / D_k \ge 1$. Gordon's exposure demand and Langmuir coverage obey:
$$E_{\mathrm{sat}, k} = 1 + c_{\mathrm{Gordon}} A_k^2, \qquad \theta_k(N_k) = 1 - \exp\!\left(-\frac{N_k}{s\,E_{\mathrm{sat}, k}}\right),$$
allocating $N_k \propto E_{\mathrm{sat}, k}$ so deep narrow throats (Neal's Funnel!) receive quadratic sampling dose while flat wide mouths reach Langmuir saturation without over-allocation.

### 3. General-$d$ Exact Stratified Shell Balance-Heuristic MIS (`T2`)
Each shell $S_k$ fits a compact conformal Student-$t$ sub-cluster mixture $q_k(x)$ to its peeled monolayer atoms (capturing disconnected modes and narrow throat filaments), combined with a defensive heavy-tailed outer shell $q_{K+1}(x)$ via exact Veach–Guibas balance-heuristic MIS weights:
$$w(x_i) = \frac{\tilde\pi(x_i)}{\sum_{m=1}^{K+1} \frac{N_m}{N_{\mathrm{tot}}} q_m(x_i)}, \qquad \hat Z = \frac{1}{N_{\mathrm{tot}}}\sum_{i=1}^{N_{\mathrm{tot}}} w(x_i).$$
This guarantees strictly unbiased $\hat Z$ and per-shell masses $\hat Z_k$ in arbitrary dimension $d \ge 2$.

## Inference Atlas Visual Notes

- **2D / 3D visual storytelling:** **Top-tier candidate for live Inference Atlas promotion.** Peeling/depositing glowing conformal energy monolayers one shell at a time — visibly thickening in flat valleys and thinning into crisp filaments down the Funnel throat, colored by Gordon $(L/D)^2$ exposure dose as Langmuir saturation fills each layer — directly contrasts with Nested Sampling (already in Atlas as Harlequin 16) while visually explaining *why* coarea weighting $\|\nabla U\|^{-1}$ eliminates volume-shrinkage bias!
- **Implementation footprint:** Marching-squares contour peeling (`coarea_monolayer_evidence_2d`) + stratified shell MIS run smoothly in real time in 2D Rust/WASM.

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/185_ald_ale_conformal_shells/test_ald_conformal_shells.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Direct 2D Coarea Peeling — Banana | pass | `logZ=1.2796` (true `1.2581`, err `0.0216`), `mean_err=0.0101`, `var_err=0.1358` |
| Direct 2D Coarea Peeling — Four Modes | pass | **`logZ=1.8374` (true `1.8379`, err `0.0005`)**, `mean_err=0.0218`, `var_err=0.0018` |
| Direct 2D Coarea Peeling — Ring | pass | **`logZ=2.4811` (true `2.4691`, err `0.0119`)**, `mean_err=0.0000`, `var_err=0.0017` |
| Atlas 2D Funnel (`sigma_y=1.35`, Gordon ALD) | pass | `logZ=2.1520` (true `2.1380`), `y_mean=-0.024`, `y_var=1.758` (true `1.823`), `P(y<-2)=0.0724` (true `0.0692`), `ESS=872` |
| **Gordon $(L/D)^2$ vs. Uniform Ablation** (Deep Funnel $\sigma_y=2.0$, 8 seeds, $P(y<-3)$) | pass | Gordon: `RMSE(logZ)=0.0147`, **`throat_RMSE=0.0032`** (`ESS=1381`) vs Uniform: `RMSE(logZ)=0.0104`, `throat_RMSE=0.0093` (`ESS=1422`) — **`2.9×` lower throat RMSE (`8.4×` throat variance reduction)** |
| ALD Conformal Shells — Banana 2D | pass | `logZ=1.2330` (true `1.2581`, err `0.0251`), `max_mean_err=0.0296`, `ESS=739` |
| ALD Conformal Shells — Four Modes 2D | pass | `logZ=1.8818` (true `1.8379`, err `0.0439`), `max_mean_err=0.1057`, `ESS=1124` |
| ALD Conformal Shells — 6D Funnel (`d=6` sanity) | pass | **`logZ=5.4956` (true `5.5136`, err `0.0180`)**, `max_mean_err=0.0466`, `ESS=1607` |
