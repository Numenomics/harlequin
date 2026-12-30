# 182 · Mo/Si 40-Bilayer Bragg Reflector — Palindromic Chebyshev Transfer-Matrix Symplectic Cavity HMC

- **Exactness tier:** `T2` (strictly symplectic, time-reversible, and MH-exact for any smooth target potential).
- **Wild DNA gene:** EUV 13.5 nm **Mo/Si 40-bilayer Bragg mirror** — periodic alternating thin films analyzed via $2 \times 2$ **Abelès characteristic transfer matrices**, where destructive/constructive Bloch interference carves an evanescent **stop-band** and low-impedance **pass-bands** governed by Chebyshev polynomials $T_N$; mapped here to a **palindromic multi-step symplectic HMC cavity** that places a Bragg stop-band across a stiff spectral gap and opens a zero-energy-error second pass-band far past the classical uniform leapfrog CFL ceiling $h < 2/\omega_{\max}$.
- **Files:** [`bragg_hmc.py`](bragg_hmc.py), [`test_bragg_hmc.py`](test_bragg_hmc.py).

## Mathematical Derivation

For a 1D harmonic mode $\omega$, any palindromic symplectic unit cell $\Psi_{\text{cell}} = D(a_0) K(b_0) D(a_1) \cdots K(b_{S-1}) D(a_S)$ ($a_{S-j} = a_j, b_{S-1-j} = b_j$) has an exact $2 \times 2$ Abelès transfer matrix $M_{\text{cell}}(\omega) \in \mathrm{SL}(2, \mathbb{R})$ with $M_{11} = M_{22} = x(\omega) = \frac{1}{2}\mathrm{tr}(M_{\text{cell}}(\omega))$.

Repeating the unit cell $N$ times (e.g., $N = 40$ bilayers, merging adjacent boundary drifts $D(a_S) \circ D(a_0) = D(2 a_0)$ so each cell costs exactly $S$ gradient evaluations) satisfies the exact **Abelès Chebyshev identity**:

$$M_{\text{Bragg}}(\omega) = M_{\text{cell}}(\omega)^N = U_{N-1}(x)\,M_{\text{cell}}(\omega) - U_{N-2}(x)\,I, \qquad \frac{1}{2}\mathrm{tr}\!\left(M_{\text{Bragg}}(\omega)\right) = T_N(x(\omega)).$$

Hence $M_{\text{Bragg}}$ is stable for **all** $N \ge 1$ iff $|x(\omega)| \le 1$, and inside any pass-band the Bloch impedance $\eta(\omega) = \sqrt{-M_{21}/(\omega^2 M_{12})}$ is $N$-invariant with exact expected energy error

$$\mathbb{E}[\Delta H(\omega)] = \frac{1}{2}\!\left(\eta(\omega) - \frac{1}{\eta(\omega)}\right)^2 \sin^2(N\theta(\omega)), \qquad x(\omega) = \cos\theta(\omega).$$

### Closed-Form Mo/Si Bilayer Bragg Resonance
For the 2-stage palindromic Mo/Si bilayer cell $D(h_1/2) K(h_{\text{eff}}) D(h_2) K(h_{\text{eff}}) D(h_1/2)$ with $h_1 + h_2 = 2 h_{\text{eff}}$, $s = 2\omega h_{\text{eff}}$, and thickness ratio $r = h_1 h_2 / (h_1 + h_2)^2 \in (0, 1/4]$:

$$x(\omega) = 1 - \frac{1}{2} s^2 + \frac{1}{8} r s^4.$$

Setting $r = \frac{4}{s_{\text{fast}}^2}\!\left(1 - \frac{2}{s_{\text{fast}}^2}\right)$ for any super-CFL effective step size $h_{\text{eff}} > \sqrt{2}/\omega_{\text{fast}}$ (e.g., $2.5\times\text{–}3.5\times$ past the uniform CFL limit $2/\omega_{\max}$!) places:
- $[0, \omega_{\text{slow}}]$ in the **first pass-band** ($|x| < 1$),
- the spectral gap $(\omega_{\text{slow}}, \omega_{\text{fast}})$ in the **Bragg stop-band** ($|x| > 1$), and
- $\omega_{\text{fast}}$ dead-center in the **second pass-band** at $x(\omega_{\text{fast}}) = 0$.

By Cayley–Hamilton, $\mathrm{tr}(M_{\text{cell}}) = 0 \implies M_{\text{cell}}^2 = -I \implies M_{\text{cell}}^{2k} = (-1)^k I$, giving **identically zero energy error** $\mathbb{E}[\Delta H(\omega_{\text{fast}})] = 0$ over any even number of bilayers (including $N = 40$!) while slow modes traverse $2.5\times\text{–}3.5\times$ more distance per gradient evaluation!

The module also provides `tune_palindromic_verlet_3stage` (pure alternating-step Verlet $(h_1, h_2, h_1)$ solved via `brentq` onto the exact Bragg zero) and `design_broadband_bcss_2stage` (Blanes–Casas–Sanz-Serna optimal 2-stage palindromic integrator for broadband nonlinear targets like Banana and Funnel).

## Inference Atlas Visual Notes

- **Visual signature:** Plotting $|x(\omega)| = |\frac{1}{2}\mathrm{tr}(M_{\text{cell}}(\omega))|$ vs. frequency $\omega$ shows a textbook photonic Bragg band diagram — first pass-band, deep stop-band across the spectral gap, and a crisp second pass-band centered right on $\omega_{\text{fast}}$ far beyond the uniform CFL cliff $2/\omega_{\max}$.
- **Caveat:** The narrow super-CFL second pass-band requires spectral separation (bimodal/gapped stiffness); on continuous broadband nonlinear spectra, the broadband BCSS palindromic parameterization smoothly delivers a 1.3×–1.9× ESS/grad boost while keeping strict MH exactness.

## Measured Test Results

Verbatim output from `pytest -q -s harlequin/projects/182_bragg_chebyshev_hmc/test_bragg_hmc.py` (`4 passed`):

| Benchmark | Integrator | $h_{\text{eff}}$ (vs CFL) | Acc Rate | minESS | Total Grads | ESS / Grad | Gain / Exactness |
|---|---|---|---:|---:|---:|---:|---|
| 40-Bilayer Bragg ($N=40$, $\omega_{\text{fast}}=10$) | Mo/Si Bilayer | `0.50` (**2.50× CFL**) | — | — | — | — | $\mathbb{E}[\Delta H] = \mathbf{0.00}$ vs Uniform $5.17 \times 10^{217}$ |
| 40-Bilayer Bragg ($N=40$, $\omega_{\text{fast}}=10$) | Mo/Si Bilayer | `0.60` (**3.00× CFL**) | — | — | — | — | $\mathbb{E}[\Delta H] = \mathbf{2.31 \times 10^{-13}}$ vs Uniform $1.20 \times 10^{245}$ |
| 40-Bilayer Bragg ($N=40$, $\omega_{\text{fast}}=10$) | Mo/Si Bilayer | `0.70` (**3.50× CFL**) | — | — | — | — | $\mathbb{E}[\Delta H] = \mathbf{5.33 \times 10^{-14}}$ vs Uniform $5.32 \times 10^{267}$ |
| Reversibility & Symplecticity (Banana & Funnel) | All 3 cavities | — | — | — | — | — | Rev err $< 10^{-11}$, $|\det D\Psi - 1| < 10^{-9}$ |
| Stiff Bimodal Gaussian 2D (rotated, $\kappa=100$) | **Bragg Mo/Si** | `0.55` (**2.75× CFL**) | **0.901** | **2,500** | **14,948** | **0.1672** | **4.37×** over opt. Uniform (`h=0.14`: `0.0383`); Unif(`0.55`) `acc=0.000` |
| Stiff Bimodal Gaussian 20D (rotated, $\kappa=100$) | **Bragg Mo/Si** | `0.55` (**2.75× CFL**) | **0.670** | **1,146** | **14,908** | **0.0768** | **4.08×** over opt. Uniform (`h=0.14`: `0.0188`); Unif(`0.55`) `acc=0.000` |
| Nonlinear Banana 2D | Broadband BCSS | `0.16` | **0.987** | — | — | **0.0077** | **1.93×** over Uniform (`h=0.11`: `0.0040`) |
| Nonlinear Funnel 2D | Broadband BCSS | `0.22` | **0.978** | — | — | **0.0172** | **1.30×** over Uniform (`h=0.15`: `0.0132`) |
