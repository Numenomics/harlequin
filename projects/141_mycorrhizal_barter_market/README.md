# 141 · Mycorrhizal carbon-phosphorus barter-market samplers

A weighted-particle sampler for unequal-peak multimodal posteriors where tall, narrow dominant modes (~20$\times$ higher peak density) outcompete wider, lower-peak minor modes during ordinary Boltzmann resampling. Particles trade target density ("carbon") against local crowding scarcity ("phosphorus") across eight symbiotic seasons, then fit full-Hessian guild Gaussians calibrated by AMIS.

| | |
| :--- | :--- |
| Output | Weighted particles and $\log \hat Z$ (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.848 held-in / 0.803 held-out, baseline $-0.566$ / $-0.817$ |
| Score | Mean over targets of `ess_ratio - 0.5 * abs(log_z_err) - 1.5 * mode_tvd - 0.3 * swd`, higher is better |

## The idea

When two narrow modes ($\sigma \approx 0.19$, 72% mass) sit alongside five wider minor modes ($\sigma \approx 0.41$, 28% mass), the narrow peaks are roughly 3 nats ($20\times$) taller than the minor peaks. Tempered Sequential Monte Carlo weights particles by point density $p(\theta_i)^\beta$ before enough particles populate each minor mode to reflect its larger volume, so multinomial resampling wipes out the minor modes by monoculture drift. In forest mycorrhizal networks, fungi trade host carbon against locally scarce mineral phosphorus: crowded roots drive down local terms of trade while uncolonized nutrient pockets pay a scarcity premium.

`run_mycorrhizal_barter` in `mycorrhizal_barter.py` disperses 320 hyphal particles across an inner Gaussian core and an outer radial shell, then runs 8 barter seasons (`2,560` calls). At season $t$, each particle evaluates a Gaussian kernel crowding estimate $\hat\rho(\theta_i)$ (`h_bw` cooling from $0.90$ to $0.50$) and resamples according to log-utility $\beta_t \log p(\theta_i) - \gamma_t \log \hat\rho(\theta_i)$ while preserving 20 spatially separated anchor leaders. Note that when $\beta_t \approx \gamma_t \approx 1$, constant utility $p(\theta)/\hat\rho(\theta) = \text{const}$ clears at volume-proportional density $\hat\rho(\theta) \propto p(\theta)$ rather than peak height. Next, up to 48 high-barter-utility candidates climb to their exact mode peaks over 11 damped-ascent steps (`528` calls), deduplicate to $\le 14$ guild hubs, probe full $D \times D$ Hessians via $D$ gradient perturbations per hub, calibrate mixture weights on 640 pilot draws via 25 EM steps, and score 512 final draws under $\log w = \log p - \log q$.

## Tricks

- Including the self-kernel term $j = i$ in $\hat\rho(\theta_i) = \frac1N \sum_j K_h(\theta_i - \theta_j)$ puts an automatic ceiling on scarcity $-\log \hat\rho_i \le \log N + \tfrac{D}{2}\log(2\pi h^2)$, so stray particles out in low-density desert ($\log p \ll -20$) cannot survive on scarcity alone.
- Selecting Stage-3 candidate hubs by barter utility $\ell - 0.9 \log \hat\rho$ and polishing 48 candidates to convergence before deduplication prevents high-density shoulder points around the two tall canopy modes from crowding out the lower-peak minor modes during non-maximum suppression.

## Guarantees

| | |
| :--- | :--- |
| In theory | The calibrated full-covariance Gaussian mixture $q$ retains a $\ge 1.5\%$ broad floor ($\sigma = 2.60$) and exact `logsumexp` density $\log q$, so importance weights $p(x_i)/q(x_i)$ and $\hat Z$ are asymptotically exact (`T2`). |
| Where it can break | Kernel crowding $\hat\rho(\theta)$ uses an isotropic Euclidean bandwidth $h_t \in [0.50, 0.90]$, and initial outer spore dispersal focuses radial distance $r \in [1.85, 3.55]$ primarily in the first three coordinates (`x_outer[:, 3:] ~ N(0, 0.75^2)`). Modes separated by less than $0.40$ or displaced to radius $> 4$ along trailing coordinates $d \ge 4$ can merge or go unseeded. |
| What the harness checks | 512 finite particles and normalized weights, at most 10,000 target calls per target (`~4,350` used), $\lvert \log \hat Z - \log Z \rvert \le 2.0$, resampled SWD $\le 3.0$ and mean error $\le 3.0$, wall time $\le 10$ s. |
| Measured | Held-in: IS-ESS 0.954 per particle, mode-weight TVD 0.047, SWD 0.096 (baseline: 0.076 ESS, 0.224 TVD, 0.290 SWD). Held-out: IS-ESS 0.940, mode-weight TVD 0.070, SWD 0.096 (baseline: 0.142 ESS, 0.351 TVD, 0.367 SWD). Wall time 1.72 s. |

## Good to know

- "Tree carbon" and "fungal phosphorus" are names for target log-density $\beta_t \log p(\theta_i)$ and negative log kernel-crowding $-\gamma_t \log \hat\rho(\theta_i)$ (related to fitness sharing in evolutionary computation); no explicit two-good price solver is needed because the Cobb-Douglas log-utility sum clears in closed form.

## Files

- `mycorrhizal_barter.py`: stratified dispersal, 8-season crowding-adjusted resampling, barter-ranked hub polishing, full Hessian Cholesky fit and AMIS EM (`run_mycorrhizal_barter`). Editable.
- `harness.py`: four 5D–8D canopy-plus-rare-niche mixture targets, Voronoi mode-weight check, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
