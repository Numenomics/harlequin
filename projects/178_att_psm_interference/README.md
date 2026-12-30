# 178 · Att-PSM Complex-Amplitude Interference Mixture IS

- **Exactness tier:** `T2` (strictly IS/IMH-exact once wave amplitudes & phases are frozen; **zero sign problem**).
- **Wild DNA gene:** Optical Lithography Resolution Enhancement Technology (RET) — **Attenuated Phase-Shift Mask (Att-PSM)**, where a partially transmissive (6–18%) MoSi absorber imparts a $\pi$ phase shift across adjacent bright apertures so destructive wave interference carves razor-sharp dark troughs while optical intensity $I(x) = |E(x)|^2 \ge 0$ stays nonnegative and attenuated background transmission eliminates nodal-zero blowup.
- **Files:** [`att_psm.py`](att_psm.py), [`test_att_psm.py`](test_att_psm.py).

## Mathematical Derivation

Define a grid-free complex Gaussian wave amplitude in $\mathbb{R}^d$:

$$A(x) = \sum_{k=1}^{K} c_k e^{i \phi_k} \sqrt{g_k(x)}, \qquad g_k(x) = \mathcal{N}(x \mid \mu_k, \Sigma_k), \qquad c_k \ge 0.$$

The unnormalized squared intensity $|A(x)|^2 \ge 0$ is strictly nonnegative everywhere (zero sign problem) and integrates in **closed form** via the analytic Bhattacharyya Gram matrix $G \in \mathbb{R}^{K \times K}$:

$$G_{jk} = \int_{\mathbb{R}^d} \sqrt{g_j(x) g_k(x)}\,dx = \exp\!\left(\tfrac{1}{4}\log|\Sigma_j| + \tfrac{1}{4}\log|\Sigma_k| - \tfrac{1}{2}\log|\Sigma_{jk}| - \tfrac{1}{8}(\mu_j - \mu_k)^\top \Sigma_{jk}^{-1} (\mu_j - \mu_k)\right),$$

where $\Sigma_{jk} = \frac{1}{2}(\Sigma_j + \Sigma_k)$ and

$$Z_A = \int_{\mathbb{R}^d} |A(x)|^2\,dx = \sum_{j,k=1}^{K} c_j c_k \cos(\phi_j - \phi_k)\,G_{jk} > 0.$$

To eliminate importance-weight blowup along destructive nodal surfaces where $A(x) = 0$, we mix $|A(x)|^2 / Z_A$ with a heavy-tailed Student-$t$ defensive floor $q_0(x)$ (the stochastic analogue of Att-PSM's 6% background transmission):

$$q(x) = (1 - \epsilon)\frac{|A(x)|^2}{Z_A} + \epsilon\,q_0(x) > 0 \quad \forall x \in \mathbb{R}^d.$$

**Exact i.i.d. sampling without approximation:** By Cauchy–Schwarz,

$$|A(x)|^2 \le \left(\sum_{k=1}^K c_k \sqrt{g_k(x)}\right)^2 \le \left(\sum_{k=1}^K c_k\right)\left(\sum_{k=1}^K c_k g_k(x)\right) \le K \sum_{k=1}^K c_k^2 g_k(x).$$

Drawing from the tight envelope mixture $p_{\text{env}}(x) = \sum_k \frac{c_k}{\sum_j c_j} g_k(x)$ and accepting with exact probability $|A(x)|^2 / M(x)$ yields exact i.i.d. draws from $|A(x)|^2/Z_A$ at theoretical acceptance rate $Z_A / (\sum_k c_k)^2$.

**Phase assignment:**
1. *Graph 2-coloring* (`assign_2color_phases`): Max-Cut 2-coloring of the Bhattacharyya overlap graph assigns $\phi_k \in \{0, \pi\}$ so neighboring lobes destructively cancel along saddles.
2. *Signed amplitude fitting* (`fit_signed_amplitudes`): L-BFGS-B minimizes weighted cross-entropy plus a smooth rejection-efficiency regularizer, automatically placing $\pi$-phase cavity lobes inside concave voids (Banana bowl, Ring hole).

## Inference Atlas Visual Notes

- **Visual signature:** On Four Modes, the checkerboard phase map ($0, \pi, \pi, 0$) carves two crisp orthogonal nodal troughs directly along $x = 0$ and $y = 0$, making wave interference immediately readable in 2D density/contour plots. On Concave Banana and Ring, signed $\pi$-phase assist lobes visibly punch out the empty concave bowl and central donut hole (`q(0)` drops 24.7× on Ring).
- **Caveat for Atlas:** Destructive sidelobes can appear if a $\pi$-phase cavity lobe is too wide relative to the surrounding ridge (analogous to real Att-PSM sidelobe printing), and on Neal's Funnel an aggressive flank cavity slightly inflates tail $\hat{k}$. Keeping cavity lobes localized and $\epsilon \in [0.03, 0.05]$ stabilizes weights.

## Measured Benchmark Summary

Measured results from `pytest -q -s harlequin/projects/178_att_psm_interference/test_att_psm.py` (`6 passed`):

| Benchmark | Att-PSM ESS | Plain GMM ESS | $\phi \equiv 0$ Wave ESS | Att-PSM $\hat{k}$ | Att-PSM $\widehat{\log Z}$ (truth 0) | Key Physics Check |
|---|---:|---:|---:|---:|---:|---|
| 1D & 2D Quadrature ($G_{jk}$, general $\phi$) | — | — | — | — | — | $\left|\int |A|^2/Z_A - 1\right| < 10^{-10}$ |
| Four Modes 2D (`lobe_sigma=1.15`) | **0.634** | 0.527 | 0.447 | 0.270 | `+0.0018` | Nodal $|A|^2 < 10^{-28}$ on axes; $q > 0$ |
| Four Modes 6D (`dim=6`) | **0.637** | 0.532 | 0.449 | 0.153 | `-0.0010` | Exact IMH acc > 0.50; moments exact |
| Concave Banana 2D | **0.416** | 0.251 | 0.387 | 0.599 (vs 0.791 $\phi{=}0$) | `-0.0083` | +66% ESS over GMM; $\pi$-phase bowl carving |
| Concave Ring 2D | **0.500** | 0.448 | 0.431 | -0.750 | `-0.0133` | Center $q(0)$ carved 24.7× (`0.00072` vs `0.01777`) |
| Neal's Funnel 2D | 0.719 | 0.865 | — | 1.035 | `+0.0025` | Exact moments & $\log Z$ with defensive floor |
