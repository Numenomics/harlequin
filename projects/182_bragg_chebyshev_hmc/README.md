# 182 · Mo/Si 40-Bilayer Bragg Reflector — Palindromic Chebyshev Transfer-Matrix Symplectic Cavity HMC

- **Exactness tier:** `T2` (strictly symplectic, time-reversible, and MH-exact for any smooth target potential).
- **Wild DNA gene:** EUV 13.5 nm **Mo/Si 40-bilayer Bragg mirror** — periodic alternating thin films analyzed via $2 \times 2$ **Abelès characteristic transfer matrices**, where destructive/constructive Bloch interference carves an evanescent **stop-band** and low-impedance **pass-bands** governed by Chebyshev polynomials $T_N$; mapped here to a **palindromic multi-step symplectic HMC cavity** that places a Bragg stop-band across a stiff spectral gap and opens a zero-energy-error second pass-band far past the classical uniform leapfrog CFL ceiling $h < 2/\omega_{\max}$.
- **Files:** [`bragg_hmc.py`](bragg_hmc.py), [`test_bragg_hmc.py`](test_bragg_hmc.py).

## Mathematical Derivation

For a 1D harmonic mode $\omega$, any palindromic symplectic unit cell $\Psi_{\text{cell}} = D(a_0) K(b_0) D(a_1) \cdots K(b_{S-1}) D(a_S)$ ($a_{S-j} = a_j, b_{S-1-j} = b_j$, strictly checked with `rtol=0.0, atol=1e-14`) has an exact $2 \times 2$ Abelès transfer matrix $M_{\text{cell}}(\omega) \in \mathrm{SL}(2, \mathbb{R})$ with $M_{11} = M_{22} = x(\omega) = \frac{1}{2}\mathrm{tr}(M_{\text{cell}}(\omega))$.

Repeating the unit cell $N$ times (e.g., $N = 40$ bilayers, merging adjacent boundary drifts $D(a_S) \circ D(a_0) = D(2 a_0)$ so each cell costs exactly $S$ gradient evaluations) satisfies the exact **Abelès Chebyshev identity**:

$$M_{\text{Bragg}}(\omega) = M_{\text{cell}}(\omega)^N = U_{N-1}(x)\,M_{\text{cell}}(\omega) - U_{N-2}(x)\,I, \qquad \frac{1}{2}\mathrm{tr}\!\left(M_{\text{Bragg}}(\omega)\right) = T_N(x(\omega)).$$

Hence $M_{\text{Bragg}}$ is stable for **all** $N \ge 1$ iff $|x(\omega)| \le 1$, and inside any pass-band the Bloch impedance $\eta(\omega) = \sqrt{-M_{21}/(\omega^2 M_{12})}$ is $N$-invariant with exact expected energy error

$$\mathbb{E}[\Delta H(\omega)] = \frac{1}{2}\!\left(\eta(\omega) - \frac{1}{\eta(\omega)}\right)^2 \sin^2(N\theta(\omega)), \qquad x(\omega) = \cos\theta(\omega).$$

### Closed-Form Mo/Si Bilayer Bragg Resonance
For the 2-stage palindromic Mo/Si bilayer cell $D(h_1/2) K(h_{\text{eff}}) D(h_2) K(h_{\text{eff}}) D(h_1/2)$ with $h_1 + h_2 = 2 h_{\text{eff}}$, $s = 2\omega h_{\text{eff}}$, and thickness ratio $r = h_1 h_2 / (h_1 + h_2)^2 \in (0, 1/4]$:

$$x(\omega) = 1 - \frac{1}{2} s^2 + \frac{1}{8} r s^4.$$

Setting $r = \frac{4}{s_{\text{fast}}^2}\!\left(1 - \frac{2}{s_{\text{fast}}^2}\right)$ satisfies $0 < r < \frac{1}{4}$ on the large-step branch whenever $s_{\text{fast}} > 2\sqrt{2 + \sqrt{2}} \approx 3.6955$, i.e. $h_{\text{eff}} > \frac{\sqrt{2 + \sqrt{2}}}{\omega_{\text{fast}}} \approx \frac{1.8478}{\omega_{\text{fast}}}$ (in particular valid for every super-CFL step size $h_{\text{eff}} > 2/\omega_{\text{fast}}$, e.g. $2.5\times\text{–}3.5\times$ CFL). This places:
- $[0, \approx 1/h_{\text{eff}}]$ in the **first pass-band** ($|x| < 1$; exact edge slightly above $1/h_{\text{eff}}$ since $r > 0$),
- the spectral gap $(\approx 1/h_{\text{eff}}, \omega_{\text{fast}})$ in the **Bragg stop-band** ($|x| > 1$), and
- $\omega_{\text{fast}}$ dead-center in the **second pass-band** at $x(\omega_{\text{fast}}) = 0$.

By Cayley–Hamilton, $\mathrm{tr}(M_{\text{cell}}) = 0 \implies M_{\text{cell}}^2 = -I \implies M_{\text{cell}}^{2k} = (-1)^k I$, giving **identically zero energy error** $\mathbb{E}[\Delta H(\omega_{\text{fast}})] = 0$ over any even number of bilayers (including $N = 40$) while slow modes traverse $2.5\times\text{–}3.5\times$ more distance per gradient evaluation.

The module also provides:
- `tune_palindromic_verlet_3stage`: pure alternating-step Verlet $(h_1, h_2, h_1)$ solved via `brentq` onto the exact Bragg zero $x(\omega_{\text{fast}}) = 0$;
- `design_broadband_mn2_2stage`: **Omelyan–Mryglod–Folk (2003) / McLachlan (1995) 2-stage minimum-norm integrator (MN2)** ($\lambda = 0.1931833275037836$);
- `design_broadband_bcss_2stage`: **Blanes–Casas–Sanz-Serna (2014) 2-stage HMC integrator (BCSS2)** ($a_1 = 0.211781$);
- `sweep_uniform_leapfrog_baseline`: multi-seed grid-search helper over $h \in [0.08, 0.18]$ and trajectory spans for fair uniform-leapfrog baselines.

## Inference Atlas Visual Notes

- **Visual signature:** Plotting $|x(\omega)| = |\frac{1}{2}\mathrm{tr}(M_{\text{cell}}(\omega))|$ vs. frequency $\omega$ shows a textbook photonic Bragg band diagram — first pass-band up to $\approx 1/h_{\text{eff}}$, deep stop-band across the spectral gap, and a crisp second pass-band centered on $\omega_{\text{fast}}$ far beyond the uniform CFL cliff $2/\omega_{\max}$.
- **Scope honesty:** The super-CFL speedup over the best swept uniform leapfrog (`2.24×` in 2D vs. `h=0.14, N=(10,16)`; `1.88×` in this 6-seed 20D run and `~1.36×` across broader 16-seed sweeps vs. `h=0.10, N=(15,25)`, due to seed variance in `min_ess` across 20 coordinates) is specific to **stiff gapped/bimodal spectra**. On continuous broadband nonlinear targets (Banana 2D, Funnel 2D) at matched $h_{\text{eff}}$, MN2, BCSS2, and uniform leapfrog are within seed noise (and uniform can outperform 2-stage integrators at larger $h_{\text{eff}}$ near steep nonlinear walls).

## Measured Benchmark Summary

Measured results from `pytest -q -s harlequin/projects/182_bragg_chebyshev_hmc/test_bragg_hmc.py` (`5 passed`; 6-seed mean ± sd on stiff Gaussians, 4-seed mean ± sd on Banana/Funnel):

| Benchmark | Integrator | $h_{\text{eff}}$ (vs CFL) | Acc Rate | ESS / Grad (mean ± sd) | Gain / Exactness |
|---|---|---|---:|---:|---|
| Palindromic Guard & Even Rounding | All cavities | — | — | — | Rejects `9e-6` asymmetry (`rtol=0`), rounds odd `lo` up to even |
| 40-Bilayer Bragg ($N=40$, $\omega_{\text{fast}}=10$) | Mo/Si Bilayer | `0.50` (**2.50× CFL**) | — | — | $\mathbb{E}[\Delta H] = \mathbf{0.00}$ vs Uniform $5.17 \times 10^{217}$ |
| 40-Bilayer Bragg ($N=40$, $\omega_{\text{fast}}=10$) | Mo/Si Bilayer | `0.60` (**3.00× CFL**) | — | — | $\mathbb{E}[\Delta H] = \mathbf{2.31 \times 10^{-13}}$ vs Uniform $1.20 \times 10^{245}$ |
| 40-Bilayer Bragg ($N=40$, $\omega_{\text{fast}}=10$) | Mo/Si Bilayer | `0.70` (**3.50× CFL**) | — | — | $\mathbb{E}[\Delta H] = \mathbf{5.33 \times 10^{-14}}$ vs Uniform $5.32 \times 10^{267}$ |
| Reversibility & Symplecticity (Banana & Funnel) | All 4 cavities | — | — | — | Rev err $< 10^{-11}$, $|\det D\Psi - 1| < 10^{-9}$ |
| Stiff Bimodal Gaussian 2D (6 seeds, $\kappa=100$) | **Bragg Mo/Si** | `0.50` (**2.50× CFL**) | **0.926** | **0.1663 ± 0.0008** | **2.24×** over best swept Uniform (`h=0.14, N=(10,16)`: `0.0743 ± 0.0034`); Unif(`0.50`) `acc=0.000` |
| Stiff Bimodal Gaussian 20D (6 seeds, $\kappa=100$) | **Bragg Mo/Si** | `0.50` (**2.50× CFL**) | **0.719** | **0.0883 ± 0.0211** | **1.88×** (`~1.36×` across 16-seed sweeps) over best swept Uniform (`h=0.10, N=(15,25)`: `0.0469 ± 0.0044`); Unif(`0.50`) `acc=0.000` |
| Nonlinear Banana 2D (4 seeds, matched $h_{\text{eff}}=0.16$) | MN2 / BCSS2 / Uniform | `0.16` | `0.990` / `0.990` / `0.980` | `0.0123` / `0.0097` / `0.0099` | Within seed noise (all unbiased) |
| Nonlinear Funnel 2D (4 seeds, matched $h_{\text{eff}}=0.22$) | MN2 / BCSS2 / Uniform | `0.22` | `0.983` / `0.989` / `0.987` | `0.0243` / `0.0183` / `0.0245` | Within seed noise (all unbiased) |
