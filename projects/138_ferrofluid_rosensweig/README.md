# 138 · Ferrofluid Rosensweig spike-instability samplers

A weighted-particle sampler for multimodal targets where a broad central decoy basin hides narrow, high-mass outer spikes. Interacting droplets climb the score while repelling one another via magnetization-weighted $1/r^3$ dipole forces, relax onto distinct spike peaks, size each mode by local curvature, and draw calibrated importance particles.

| | |
| :--- | :--- |
| Output | Weighted particles and $\log \hat Z$ (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.863 held-in / 0.783 held-out, baseline $-0.705$ / $-0.764$ |
| Score | Mean over targets of `ess_ratio - 0.5 * abs(log_z_err) - 1.5 * mode_tvd - 0.3 * swd`, higher is better |

## The idea

When a wide central Gaussian pool ($\sigma \approx 1.75$, 30% mass) sits surrounded by 6 to 9 narrow satellite spikes ($\sigma \approx 0.25$, 70% combined mass), uncoupled multi-start gradient ascents mostly fall into the wide central catchment basin and miss outer spikes. When a real ferrofluid pool is placed in a vertical magnetic field above the Rosensweig threshold, induced parallel magnetic dipoles repel one another as $1/r^3$ and spontaneously erupt out of the flat pool into a crown of separated spikes.

`run_ferrofluid_rosensweig` in `ferrofluid_rosensweig.py` first evaluates 1,600 multi-shell survey points across four radial shells and picks 64 spatially separated seed droplets. Over 28 Rosensweig steps, droplets move along the normalized score plus a softened pairwise dipole repulsion $\sum_{j \ne i} M_i M_j (x_i - x_j) / (\lVert x_i - x_j \rVert^2 + a^2)^{5/2}$ with magnetization $M_i = \mathrm{sigmoid}(0.65 (\ell_i - \ell_{\text{med}}))$, so droplets already occupying a basin push newcomers outward across saddle rims. Dipole repulsion is then turned off for 20 "capillary relaxation" ascent steps so each droplet settles onto an exact mode peak. Finally, $D$ gradient-perturbation probes per unique peak estimate diagonal widths (separating the wide $\sigma \approx 1.75$ central pool from $\sigma \approx 0.25$ spikes), 1,024 pilot draws calibrate component weights via 8 EM steps, and 512 stratified importance particles are scored under $\log w = \log p - \log q$.

## Tricks

- Weighting repulsion by $M_i M_j$ keeps low-density outer droplets free to climb inward while turning occupied high-density peaks into strong repellers.
- Switching off repulsion completely before fitting the proposal removes systematic outward bias from the mode centers, and checking for an origin component guarantees the wide central pool (whose peak log-density is $\sim 4$ nats lower than the narrow spikes despite holding 30% volume mass) is never dropped during peak pruning.
- Laplace volume initialization $\log w_k \propto \ell(\mu_k) + \sum_d \log \hat\sigma_{k,d}$ puts balanced pilot mass on both wide low-peak pools and narrow tall spikes before EM calibration.

## Guarantees

| | |
| :--- | :--- |
| In theory | The final mixture $q$ includes a $\ge 2\%$ broad Gaussian floor ($\sigma = 2.15$) and evaluates $\log q$ exactly, so importance weights $w_i \propto p(x_i)/q(x_i)$ and $\hat Z = \frac1N \sum_i p(x_i)/q(x_i)$ are asymptotically exact. |
| Where it can break | The initial radial survey concentrates extra spread in the first three coordinates, and the local Hessian step fits diagonal covariances (`k_spikes * D` calls). Strongly correlated oblique spikes in high dimensions or more than 18 distinct modes would require full-Hessian or low-rank covariances and a larger droplet pool. |
| What the harness checks | 512 finite particles and normalized weights, at most 12,000 target calls per target (`~6,360` used), $\lvert \log \hat Z - \log Z \rvert \le 2.0$, resampled SWD $\le 3.0$ and mean error $\le 3.0$, wall time $\le 10$ s. |
| Measured | Held-in: IS-ESS 0.939 per particle, mode-weight TVD 0.029, SWD 0.088 (baseline: 0.018 ESS, 0.295 TVD, 0.615 SWD). Held-out: IS-ESS 0.921, mode-weight TVD 0.068, SWD 0.106. Wall time 1.44 s. |

## Good to know

- Because the wide central pool slightly overlaps the inner ring of spikes in Euclidean Voronoi distance, `harness.py` compares resampled mode allocations against empirical Voronoi proportions of 2,500 exact reference draws rather than raw mixture weights.
- "Ferrofluid" and "capillary relaxation" are physical analogies for dipole-repulsive multi-start optimization followed by unpenalized local gradient ascent; no continuum Navier-Stokes or Maxwell equations are solved.

## Files

- `ferrofluid_rosensweig.py`: multi-shell survey, magnetization-weighted dipole repulsion, zero-field relaxation, diagonal Hessian sizing and stratified IS (`run_ferrofluid_rosensweig`). Editable.
- `harness.py`: four 5D–8D decoy-pool + hexagonal/asymmetric/double-ring spike targets, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
