# 180 · SMO Off-Axis Pupil Steering + SADP/SAQP Self-Aligned Spacer Normal-Bundle Patterning

- **Exactness tier:** `T2` (strictly IS/IMH-exact on a reach-verified injective tubular collar + defensive tail).
- **Wild DNA gene:** Lithography **Source-Mask Optimization (SMO)** — shaping the illumination pupil into dipole/quadrupole/annular off-axis poles aligned to dominant pattern spatial frequencies — paired with **Self-Aligned Double/Quadruple Patterning (SADP/SAQP)**, where a coarse mandrel curve $\gamma(t)$ receives conformal sidewall spacers at normal offsets $\pm\delta\,\mathbf{n}(t)$ to pitch-double or pitch-quadruple thin curved geometries.
- **Files:** [`smo_sadp.py`](smo_sadp.py), [`test_smo_sadp.py`](test_smo_sadp.py).

## Mathematical Derivation

### 1. SMO Off-Axis Pupil Steering
Given pilot probes $\{x_i, w_i\}$, compute the excess spatial-frequency power spectrum above a unimodal Gaussian envelope:

$$\Delta S(\mathbf{k}) = \left|\sum_i \bar{w}_i e^{-i \mathbf{k}^\top (x_i - \bar\mu)}\right|^2 - \exp\!\left(-\mathbf{k}^\top \hat\Sigma \mathbf{k}\right).$$

Angularly separated non-maximum suppression ($|\hat{\mathbf{k}}_i \cdot \hat{\mathbf{k}}_j| < 0.82$, i.e. $\ge 35^\circ$ separation so higher harmonics along a single dipole axis are not double-counted) identifies distinct off-axis spectral axes $\{\pm\mathbf{k}_p\}$ with wavelengths $\lambda_p = 2\pi/\|\mathbf{k}_p\|$. Across 8/8 seeds this classifies Four Modes as `quadrupole`, Two-Moons / parallel twin bands as `dipole`, and Ring as `annular`, and initializes pitch-matched anisotropic sub-exposures.

### 2. SADP/SAQP Normal-Bundle Patterning
For a smooth $C^2$ mandrel curve $\gamma: [t_{\min}, t_{\max}] \to \mathbb{R}^2$ (closed circle or fitted polynomial) with unit normal $\mathbf{n}(t)$ and signed curvature $\kappa(t)$, define the normal-bundle map

$$\Phi(t, r) = \gamma(t) + r\,\mathbf{n}(t), \qquad t \in (t_{\min}, t_{\max}),\; r \in (-r_{\max}, r_{\max}),$$

where $r_{\max} \le 0.85 \cdot \mathrm{reach}(\gamma)$ is verified against both curvature radius $1/\max|\kappa(t)|$ and global pairwise non-self-intersection so $\Phi$ is a **strict global diffeomorphism** onto the tubular collar $\mathcal{C}$. Its exact Jacobian determinant is

$$|\det D\Phi(t, r)| = \|\gamma'(t)\| \cdot |1 - \kappa(t) r| > 0.$$

Given any normalized tangential density $p_T(t)$ on $(t_{\min}, t_{\max})$ and truncated sidewall spacer mixture $p_R(r) = \sum_{s=1}^S w_s \mathcal{N}_{\text{trunc}}(\delta_s, \sigma_s^2; -r_{\max}, r_{\max})$ ($S=1$ single ridge, $S=2$ SADP pitch-doubling, $S=4$ SAQP pitch-quadrupling), the pushforward collar density is exact:

$$q_{\text{collar}}(x) = \frac{p_T(t^*(x))\,p_R(r^*(x))}{\|\gamma'(t^*(x))\|\,|1 - \kappa(t^*(x)) r^*(x)|}\,\mathbb{I}(x \in \mathcal{C}),$$

with exact inversion $x \mapsto (t^*, r^*)$ (closed-form polar for circles; dense-table init + 12 vectorized Newton steps on $(x - \gamma(t))\cdot \gamma'(t) = 0$ for polynomials). For $d > 2$, an orthogonal Gaussian fiber covers $\mathbb{R}^{d-2}$. Mixing with a heavy-tailed Student-$t$ defensive component $q_0(x)$ yields strictly positive, normalized `T2` importance weights everywhere.

## Inference Atlas Visual Notes

- **Visual signature:** On Two-Moons, a single coarse parabolic mandrel curve visibly splits into two conformal sidewall spacer ribbons at $\pm\delta\,\mathbf{n}(t)$ bounded by the reach-verified tubular collar. On Four Modes, the 2D spectral map $\Delta S(\mathbf{k})$ lights up four crisp quadrupole off-axis poles before placing the steered sub-exposures.
- **Benchmark protocol disclosure (oracle pilot):** In `test_smo_sadp.py`, both SMO/SADP and the isotropic single-exposure baseline are fitted on the **same oracle pilot draws** from `target.exact_sample` (`1,500–2,000` draws). These benchmarks therefore isolate proposal-geometry resolution efficiency given a pilot cloud, not cold-start pilot discovery cost.

## Measured Benchmark Summary

Measured results from `pytest -q -s harlequin/projects/180_smo_sadp_spacers/test_smo_sadp.py` (`4 passed`; oracle pilot shared with baseline):

| Benchmark | Method | ESS | Isotropic Baseline ESS | Gain | $\widehat{\log Z}$ (truth 0) | Exactness Check |
|---|---|---:|---:|---:|---:|---|
| Jacobian & Inverse (Poly + Circle) | Normal bundle | — | — | — | — | 4th-order FD match $< 1.2 \times 10^{-11}$, round-trip $< 10^{-11}$ |
| Collar Quadrature (Circle SADP & Poly SAQP) | Normal bundle | — | — | — | — | $\left|\int_{\mathcal{C}} q_{\text{collar}} - 1\right| < 3 \times 10^{-3}$ (grid) |
| SMO Pupil Classification (8 seeds each) | Angular NMS $\Delta S(\mathbf{k})$ | — | — | — | — | Four Modes `quadrupole`, Two-Moons `dipole`, Ring `annular` (8/8 each) |
| Four Modes 2D | SMO (`quadrupole`) | **0.965** | 0.142 | **6.8×** | `+0.0014` | Exact IS moments |
| Ring 2D | SADP Circle Mandrel | **0.961** | 0.219 | **4.4×** | `+0.0017` | Exact IS moments |
| Two-Moons 2D | SADP Twin Spacers | **0.687** | 0.260 | **2.6×** | `-0.0031` | Single midline mandrel $\to$ 2 bands |
| Banana 2D | SADP Poly Mandrel | **0.910** | 0.126 | **7.2×** | `-0.0017` | Exact IS moments |
| Banana 6D (`d=6`) | SADP 2D + 4D Fiber | **0.895** | 0.029 | **30.6×** | `-0.0028` | Exact IS moments in 6D |
