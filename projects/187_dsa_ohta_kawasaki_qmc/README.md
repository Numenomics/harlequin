# 187 · Directed Self-Assembly (DSA) Ohta–Kawasaki Block-Copolymer Microphase Hyperuniform QMC

**Exactness tier:** `T3` (raw self-assembled droplets) $\to$ `T2` (strictly MIS-exact stratified mixture)

## Wild DNA Gene

In semiconductor Directed Self-Assembly (DSA), lithography prints sparse **chemoepitaxy guiding pins** $g(x)$ to direct diblock copolymers (PS-b-PMMA). Minimizing the **Ohta–Kawasaki nonlocal free energy** — short-range interfacial cohesion (posterior attraction) competing against long-range $(-\Delta + \kappa^2)^{-1}$ chain-connectivity repulsion — spontaneously relaxes interacting droplets into a well-spaced equilibrium configuration (Class-I hyperuniform on uniform periodic domains with $S(k) \to 0$ as $k \to 0$), which we then elevate to a strictly `T2` unbiased Multi-Importance Sampling (MIS) mixture.

## Mathematical Formulation

### 1. Ohta–Kawasaki Nonlocal Droplet Free Energy (`T3`)
Given $K$ interacting droplet centers $C = \{c_i\}_{i=1}^K \subset \mathbb R^d$ and optional guiding pins $\{p_m\}$:
$$\mathcal F_{\mathrm{OK}}(C) = \frac{1}{K}\sum_{i=1}^K \big[\beta_{\mathrm{coh}}\,U(c_i) + g(c_i)\big] + \frac{\alpha_{\mathrm{OK}}}{K^2}\sum_{1 \le i < j \le K} G_\kappa(\|c_i - c_j\|),$$
where $U(x) = -\log\tilde\pi(x)$, $g(x) = -\gamma_{\mathrm{pin}}\sum_m \exp(-\|x - p_m\|^2/(2\sigma_{\mathrm{pin}}^2))$, and $G_\kappa(r)$ is the smoothed Green's function of $(-\Delta + \kappa^2)^{-1}$ (with $r = \sqrt{\|c_i - c_j\|^2 + \epsilon^2}$):
- $d = 2, \kappa = 0$: exact 2D Coulomb Green's function $G_0(r) = -\frac12\log(r^2 + \epsilon^2)$ (up to $1/(2\pi)$);
- $d = 2, \kappa > 0$: exact 2D screened Helmholtz Green's function $G_\kappa(r) = K_0(\kappa r)$ (derivative $-\kappa K_1(\kappa r)\frac{c_i - c_j}{r}$);
- $d \ge 3$: screened Yukawa surrogate $G_\kappa(r) = (r^2 + \epsilon^2)^{-(d-2)/2} e^{-\kappa r} / (d - 2)$ (exact screened Green's function of $(-\Delta + \kappa^2)^{-1}$ at $d = 3$, and exact Coulomb Green's function at $\kappa = 0$ for all $d \ge 3$).

### 2. Elevation to Strictly Exact Stratified Balance-Heuristic MIS (`T2`)
Each relaxed droplet $c_i$ is equipped with a nearest-neighbor-adapted local covariance $\Sigma_i$ ($q_i(x) = \mathcal N(x \mid c_i, \Sigma_i)$), augmented by a single heavy-tailed Student-$t$ defensive background component $q_0(x)$. Drawing $m$ stratified antithetic samples per droplet ($N_i = m$, $N_0 = m_0$, $N_{\mathrm{tot}} = Km + m_0$) and applying exact Veach–Guibas balance-heuristic MIS weights:
$$w(x) = \frac{\tilde\pi(x)}{\sum_{r=0}^K \frac{N_r}{N_{\mathrm{tot}}}\,q_r(x)}, \qquad \hat Z = \frac{1}{N_{\mathrm{tot}}}\sum_{j=1}^{N_{\mathrm{tot}}} w(x_j)$$
guarantees strict finite-sample unbiasedness $\mathbb E[\hat Z] = Z$ (`T2`).

## Honest Scope, Cost & Baseline Notes
- **Hyperuniformity domain:** Textbook Class-I hyperuniformity ($S(k) \to 0$ as $k \to 0$, spacing CV `0.007`) is verified on the separate **2D periodic flat torus** $(-\Delta)^{-1}$ box (`relax_periodic_coulomb_box_2d`). On non-uniform posteriors, equilibrium droplet density varies with $\pi(x)$, yielding higher spacing CVs (`0.115` on Four Modes, `0.416` on Banana, `0.443` on Funnel, `0.039` on 6D GMM).
- **Mode discovery vs. guiding pins:** On Four Modes, `4/4` mode coverage comes from the broad initial droplet placement across the domain; initializing all droplets tightly around a single pin (`init_mode="pin_clustered"`, `alpha_ok=28`) covers only `1/4` modes because the ~50-nat Gaussian valley barrier exceeds single-well Coulomb pressure.
- **Fair comparison & relaxation cost:** L-BFGS-B droplet relaxation costs ~`1,280–4,224` target `(log_prob + grad)` evaluations. Against broad i.i.d. Student-$t$ IS (matched fresh seeds), Ohta–Kawasaki MIS cuts `log Z` variance by **`4.2×`** (Four Modes) to **`5.0×`** (Banana). Against a **fair importance-resampled GMM** (`fit_fair_is_gmm_droplets`, 1,200 broad pilot draws + k-means++ + matched `antithetic=True`), the importance-resampled GMM actually achieves lower RMSE (`0.0138` vs `0.0273` on Four Modes; `0.0139` vs `0.0256` on Banana) in 2D because broad 2D IS already covers the full support tightly without Coulomb repulsion pushing droplets into the tails. Ohta–Kawasaki's strength is gradient-driven deterministic self-assembly and visual spatial regularity, not beating 2D importance-resampled GMMs when a good 2D importance envelope is already available.

## Inference Atlas Visual Notes

- **2D / 3D visual storytelling:** **Top candidate for live Inference Atlas promotion.** Watching $K$ microphase droplets spontaneously relax under nonlocal $(-\Delta)^{-1}$ repulsion into a regular lattice conforming to Banana crescents, Funnel throats, and Four Modes — followed by `T2` exact stratified MIS weighting — provides a visually distinct two-phase sampling rhythm complementary to SVGD and Laguerre SDOT.

## Measured Test & Benchmark Results

Command: `pytest -q -s harlequin/projects/187_dsa_ohta_kawasaki_qmc/test_dsa_ohta_kawasaki_qmc.py`

| Test / Benchmark | Result | Verbatim Measured Output |
|---|---|---|
| Ohta–Kawasaki Gradient FD Check (2D Coulomb $\kappa=0$, 2D exact $K_0(\kappa r)$ $\kappa=0.3$, 6D $\kappa=0.2$) | pass | max error $< 10^{-7}$ across all targets |
| Class-I Hyperuniformity (2D periodic $(-\Delta)^{-1}$ torus, $N=64$) | pass | **`S_OK[:3]=[0.0, 0.0, 0.0]`** vs `S_iid[:3]=[1.092, 0.9589, 1.0502]`; spacing CV **`0.007`** vs i.i.d. `0.547` |
| Atlas 2D Four Modes (broad + 1 pin vs pin-only init) | pass | `broad+1pin covered=4/4` (`pin_clustered=1/4`), `logZ=1.8174` (true `1.8379`), `mean_err=0.0134`, `ESS=1381`, `spacing_CV=0.115`, `relax_evals=1280` |
| Atlas 2D Banana (`T2` MIS) | pass | `logZ=1.2807` (true `1.2581`, err `0.0226`), `max_mean_err=0.0162`, `ESS=1055`, `spacing_CV=0.416`, `relax_evals=4000` |
| Atlas 2D Funnel (`T2` MIS) | pass | `logZ=2.1289` (true `2.1380`, err `0.0091`), `max_mean_err=0.0156`, `ESS=2406`, `spacing_CV=0.443`, `relax_evals=4224` |
| 6D 3-Mode GMM (`d=6`) | pass | `logZ=0.0053` (true `0.0000`, err `0.0053`), `max_mean_err=0.0663`, `ESS=2845`, `spacing_CV=0.039`, `relax_evals=4110` |
| Fair Comparison — Four Modes (12 fresh seeds, `antithetic=True`) | pass | `RMSE(logZ)`: OK `0.0273` (`ESS=985`, `relax_evals=1353`) vs Fair-IS-GMM **`0.0138`** (`ESS=1601`, `0.26×` var ratio) vs i.i.d. IS `0.0562` (`ESS=212`, **`4.2×`** var red) |
| Fair Comparison — Banana (12 fresh seeds, `antithetic=True`) | pass | `RMSE(logZ)`: OK `0.0256` (`ESS=1196`, `relax_evals=2389`) vs Fair-IS-GMM **`0.0139`** (`ESS=1598`, `0.29×` var ratio) vs i.i.d. IS `0.0571` (`ESS=280`, **`5.0×`** var red) |
