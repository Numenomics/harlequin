# 143 · Twisted bilayer Moiré spectral-demodulator generators

A gradient-free implicit sampler for corrugated multi-wavevector interference posteriors (25 to 45 separated lattice dimples in 4D–6D) on a 900-evaluation budget. It probes 1D axial gratings alongside conjugate tilted shear lines in 2D coordinate planes to break sign and pairing degeneracy across wavevector components, polishes the quadratic-plus-cosine model by nonlinear least squares, and draws samples by envelope rejection.

| | |
| :--- | :--- |
| Output | Unweighted draws without a tractable $\log q$ (`implicit_generator`) |
| Exactness tier | `T4`, projection onto a parametric quadratic-plus-Fourier surrogate |
| Status | PoC. Score $-0.076$ held-in / $-0.057$ held-out, baseline $-0.184$ / $-0.179$ |
| Score | Minus the mean over targets of `swd + 0.5 * energy_distance + 2.0 * mmd_rbf`, higher is better |

## The idea

When a smooth Gaussian envelope is modulated by two or three oblique cosine waves $\sum_m A_m \cos(k_m^\top \theta + \phi_m)$ ($A_m \approx 1.5$), peak-to-trough density varies by $400\times$ to $990\times$ across dozens of isolated dimples. Under a 900-call gradient-free budget in 4D to 6D, random probes visit only a fraction of the dimples, and 1D axial FFTs along $t e_d$ measure $\lvert k_{m,d} \rvert$ up to an unresolved $\pm$ sign and unknown pairing across coordinates. Stacking a second sampling grating tilted at slope $\alpha$ inside each $(e_0, e_d)$ plane produces sum and difference beat frequencies $k_{m,0} \pm \alpha k_{m,d}$ while setting all other coordinates $\theta_j = 0$, uniquely locking the signed coordinate $k_{m,d}$ to its anchor frequency $k_{m,0}$.

`generate_moire_samples` in `twisted_bilayer_moire.py` spends $\le 885$ calls on three probe layers: 49-point axial lines $t e_d$, 23-point conjugate tilted lines $t(e_0 \pm 0.63707\, e_d)$ (plus 19-point secondary lines $t(e_1 - 0.57735\, e_d)$ in case $k_{m,0} = 0$), and $\ge 150$ broad Gaussian probes in $\mathbb R^D$ to lock off-diagonal envelope covariance. After subtracting an initial ordinary-least-squares quadratic fit, it peels up to 4 wavevectors sequentially by scanning 1D frequencies on the strongest anchor axis, matching each $k_d$ across the 2D plane slice, and running trust-region nonlinear least squares (`scipy.optimize.least_squares`) jointly over the full quadratic precision matrix and all discovered wavevectors. Finally, it draws 1,000 samples from the fitted surrogate by exact envelope rejection against $\mathcal N(\hat\mu_0, \hat\Lambda^{-1})$.

## Tricks

- Restricting the tilted Moiré lines to 2D coordinate planes $\mathrm{span}(e_a, e_d)$ zeroes out $\theta_j$ for every $j \notin \{a, d\}$, reducing a $D$-dimensional frequency search ($O(G^D)$) to $D - 1$ independent 1D scans ($O(D \cdot G)$) before full-space joint polishing.
- Re-solving linear amplitudes `[beta_quad, u_m, v_m]` by exact `lstsq` before each joint trust-region step brings surrogate RMSE below $10^{-3}$ nats in a single pass, at zero additional target queries.

## Guarantees

| | |
| :--- | :--- |
| In theory | Within `T4`, if $\log p(\theta)$ belongs to the quadratic-plus-$M$-cosine family ($M \le 4$, $\lvert k_{m,d} \rvert \le 4.8$) with positive-definite carrier $\Lambda$, noiseless recovery on $> 800$ non-degenerate probes reconstructs $\log p$ up to machine tolerance, and envelope rejection draws exact i.i.d. samples from the reconstructed density. |
| Where it can break | This is a `T4` parametric spectral projection, not an asymptotically exact general-purpose sampler: non-quadratic envelopes (e.g. heavy Student-$t$ or quartic walls), localized non-periodic bumps, more than 4 cosine modes, or spatial frequencies above the axial Nyquist cutoff ($\lvert k_{m,d} \rvert > 4.8$) leave systematic unmodeled residuals that rejection sampling from the surrogate never corrects. |
| What the harness checks | Gradient-free interface (`allow_grad = False`), at most 900 `log_prob` calls per target, 1,000 finite draws, `gate_projection_generalization` (`min_held_out = -10.0`), wall time $\le 10$ s. |
| Measured | Held-in: SWD 0.074, energy distance 0.001, RBF MMD 0.0005 (baseline: SWD 0.162, ED 0.023, MMD 0.0052). Held-out: SWD 0.057, energy distance 0.000, RBF MMD 0.0000 (baseline: SWD 0.154, ED 0.028, MMD 0.0052). Wall time 3.70 s. |

## Good to know

- All four benchmark targets in `harness.py` are exact instances of the quadratic-plus-cosine family ($M = 2$ or $3$ wavevectors), which explains why held-out energy distance and MMD reach statistical zero once the wavevectors lock. On non-sinusoidal corrugated landscapes, accuracy would depend on how many Fourier modes fit within the 4-mode cap.
- "Magic-angle twisted bilayer" refers to pairing axial gratings with irrational-slope shear lines $\alpha = \tan 32.5^\circ$ for beat-frequency disambiguation, not electronic tight-binding band structure.

## Files

- `twisted_bilayer_moire.py`: 3-layer Moiré probe design, 2D-plane wavevector peeling, joint nonlinear least squares and surrogate envelope rejection (`generate_moire_samples`). Editable.
- `harness.py`: four 4D–6D two- and three-wavevector interference superlattice targets with exact rejection reference draws, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
