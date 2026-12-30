# 185 · Self-Limiting ALD/ALE Conformal Monolayer Shell Peeling

**Exactness tier:**
- **Engine A (`coarea_monolayer_evidence_2d`):** `T3` (deterministic 2D coarea marching-squares grid quadrature using exact $\|\nabla U\|^{-1}$ weighting — zero Nested Sampling $e^{-i/N}$ volume-shrinkage assumption, deterministic $O(h^2)$ grid discretization error vanishing as `grid_n -> inf`).
- **Engine B (`run_ald_conformal_shells`):** `T2` (strictly finite-sample unbiased stratified conformal shell Balance-Heuristic MIS in arbitrary $d \ge 2$; coarea thickness $\Delta u / \|\nabla U\|$ informs shell geometry and Gordon/Langmuir dose allocation, while MIS weights guarantee $\mathbb E[\hat Z] = Z$ without weighting MIS draws by $\|\nabla U\|^{-1}$).

## Wild DNA Gene

Atomic Layer Deposition (ALD) and Atomic Layer Etching (ALE) grow or strip **conformal single-atom-thick monolayers** via self-limiting Langmuir surface chemistry. Inside high-aspect-ratio 3D trenches or vias of depth $L$ and diameter $D$, Knudsen diffusion obeys **Gordon's $(L/D)^2$ exposure law**: precursor dose needed to conformally coat the bottom of a narrow throat scales quadratically with $(L/D)^2$, while self-limiting Langmuir saturation caps dose on already-saturated flat bulk surfaces.

## Mathematical Formulation

### Engine A: Direct 2D Coarea Monolayer Quadrature (`T3`)
By the coarea formula,
$$\int_{S_k} h(x)\,e^{-U(x)}\,dx = \int_{u_{k-1}}^{u_k} e^{-u}\left(\oint_{\{U(x)=u\}} \frac{h(x)}{\|\nabla U(x)\|}\,d\mathcal H^{d-1}(x)\right) du.$$
`coarea_monolayer_evidence_2d` peels conformal contours $\{U(x) = u\}$ on a 2D grid and integrates $\|\nabla U(x)\|^{-1} ds$ under the change of variables $u = u_{\min} + t^2$ ($du = 2t\,dt$), which stays $C^\infty$ at 0D point peaks (Banana, Four Modes) while removing the integrable $(u - u_{\min})^{-1/2}$ coarea singularity along 1D crests (Ring/Donut).

### Engine B: General-$d$ Gordon $(L/D)^2$ + Langmuir-Capped Stratified Shell MIS (`T2`)
1. **Multi-start ALE shell discovery:** Runs broad box probes, coordinate-axis probes (explicitly disclosed below), damped gradient-ascent peeling, and short shell-restricted RWMH walks to populate shells $S_k = \{u_{k-1} \le U(x) < u_k\}$ ($k=1,\dots,K$).
2. **Gordon $(L/D)^2$ + concave Langmuir waterfilling & safety cap:** Measures each shell's aspect ratio $A_k = L_k / D_k$ from span/depth $L_k$ vs. cross-section/inverse-gradient width $D_k$, giving demand $E_{\mathrm{sat}, k} = 1 + c_{\mathrm{Gordon}} A_k^2$ and saturation scale $\tau_k = s_0 E_{\mathrm{sat}, k}$. Solves the concave Langmuir waterfilling program
   $$\max_{N_{\min} \le N_k \le N_k^{\mathrm{cap}}} \sum_{k=1}^K E_{\mathrm{sat},k}^{1.25}\big(1 - e^{-N_k / \tau_k}\big) \quad \text{s.t. } \sum_k N_k = N_{\mathrm{tot}}$$
   by KKT bisection, where $N_k^{\mathrm{cap}} = \tau_k(-\ln(1 - \theta_{\mathrm{cap}}))$ is a per-shell 95% Langmuir coverage safety cap. Because $w_k = E_{\mathrm{sat},k}^{1.25}$ grows faster than $\tau_k \propto E_{\mathrm{sat},k}$, $N_k/\tau_k$ rises gently with aspect ratio: most budget routes quadratically into high-$(L/D)^2$ throats via $\tau_k$, and when the 95% safety cap binds at high budgets it binds the highest-demand shell first (it is inactive at the default Funnel benchmark budgets below, where coverage sits around ~88–90%).
3. **Exact Balance-Heuristic MIS:** Fits compact Student-$t$ sub-clusters inside each shell plus a defensive heavy-tailed outer shell $q_{K+1}$, weighting all draws by $w(x_i) = \tilde\pi(x_i) / \sum_{m=1}^{K+1} \frac{N_m}{N_{\mathrm{tot}}} q_m(x_i)$.

## Assumptions & Disclosure Notes
- **Pilot discovery cost & axis probes:** Engine B's shell discovery uses ~`4,150–4,560` pilot target evaluations (density + gradient) in 2D and includes $2d + 8$ coordinate-axis probes (which specifically aid discovery of axis-aligned narrow throats such as Neal's Funnel; on arbitrarily rotated throats, pilot discovery relies on the random multi-start peeling seeds).
- **Engine separation:** Engine A directly integrates $\|\nabla U\|^{-1}$ (`T3` deterministic grid); Engine B achieves strict `T2` unbiasedness via stratified Balance-Heuristic MIS and uses $\|\nabla U\|^{-1}$ only to characterize shell geometry and allocate Gordon/Langmuir sample budgets.

## Inference Atlas Visual Notes

- **2D / 3D visual storytelling:** **Strong candidate for live Inference Atlas promotion.** Peeling/depositing glowing conformal energy monolayers one shell at a time — visibly thickening in flat valleys and thinning into crisp filaments down the Funnel throat, colored by Gordon $(L/D)^2$ exposure dose as Langmuir saturation fills each layer — directly contrasts with Nested Sampling (Harlequin 16) while visually showing how coarea thickness $\|\nabla U\|^{-1}$ replaces stochastic $e^{-i/N}$ shrinkage.

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/185_ald_ale_conformal_shells/test_ald_conformal_shells.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Engine A (`T3`) 2D Coarea Peeling — Banana | pass | `logZ=1.2796` (true `1.2581`, err `0.0216`), `mean_err=0.0101`, `var_err=0.1358` |
| Engine A (`T3`) 2D Coarea Peeling — Four Modes | pass | **`logZ=1.8374` (true `1.8379`, err `0.0005`)**, `mean_err=0.0218`, `var_err=0.0018` |
| Engine A (`T3`) 2D Coarea Peeling — Ring | pass | **`logZ=2.4811` (true `2.4691`, err `0.0119`)**, `mean_err=0.0000`, `var_err=0.0017` |
| Langmuir Self-Limiting Saturation Waterfilling ($1500 \to 3000 \to 3400$) | pass | `alloc [40, 60, 243, 1157] -> [73, 158, 536, 2233] -> [91, 194, 644, 2471]`, `bulk_delta=33`, `throat_delta=1076`, `cov_sat=[0.912, 0.925, 0.943, 0.950]` |
| Engine B (`T2`) Atlas 2D Funnel ($\sigma_y=1.35$) | pass | `logZ=2.1719` (true `2.1380`), `y_mean=+0.007`, `y_var=1.753` (true `1.823`), `P(y<-2)=0.0591` (true `0.0692`), `ESS=656`, `pilot_evals=4563` |
| **40-Seed Gordon $(L/D)^2$ vs. Uniform Ablation** (Deep Funnel $\sigma_y=2.0$, $P(y<-3)$) | pass | Gordon: `RMSE(logZ)=0.0208`, **`throat_RMSE=0.0066`** (`ESS=917`) vs Uniform: `RMSE(logZ)=0.0186`, `throat_RMSE=0.0081` (`ESS=918`) — **`1.49×` throat variance reduction** (multi-seed CI ~`1.05–2.46×` across 60 fresh seeds; `avg pilot_evals=4152`) |
| Engine B (`T2`) ALD Shells — Banana 2D | pass | `logZ=1.2330` (true `1.2581`, err `0.0251`), `max_mean_err=0.0296`, `ESS=739` |
| Engine B (`T2`) ALD Shells — Four Modes 2D | pass | `logZ=1.8239` (true `1.8379`, err `0.0140`), `max_mean_err=0.0355`, `ESS=1028` |
| Engine B (`T2`) ALD Shells — 6D Funnel (`d=6`) | pass | **`logZ=5.5308` (true `5.5136`, err `0.0172`)**, `max_mean_err=0.0493`, `ESS=1325` |
