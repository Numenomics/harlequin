# 135 · Holographic AdS/CFT Poincaré bulk-boundary samplers

A finite-sample unbiased (`T0`) Feynman-Kac particle sampler that anneals from a broad "IR bulk" Gaussian down to sharp multimodal "UV boundary" targets along uniform proper-distance steps in Poincaré hyperbolic geometry, scaling HMC step sizes with bulk depth $z_k$.

| | |
| :--- | :--- |
| Output | Weighted particles and unbiased $\hat Z$ replicates (`weighted_particles`) |
| Exactness tier | `T0`, finite-sample unbiased for $Z$ |
| Status | PoC. Score 0.538 held-in / 0.515 held-out, baseline $-0.369$ / $-0.542$ |
| Score | Mean over targets of `mean_ess_ratio - 0.8 * log_Z_rmse - 0.4 * swd` across 8 independent replicates, higher is better |

## The idea

When modes have small width ($\sigma_{\text{UV}} \approx 0.28$) and wide separation ($\approx 4.5$), flat-Euclidean AIS with a fixed step size faces a mismatch: steps small enough for the final modes barely cross between modes early on, while linear $\beta$ schedules dump most of the curvature change into the first step. Viewing the $D$-dimensional target as the $z = z_{\text{UV}}$ boundary of $(D+1)$-dimensional Poincaré half-space $ds^2 = (d\theta^2 + dz^2)/z^2$ suggests slicing uniformly in hyperbolic radial proper distance $\rho = \log z$ and scaling horizontal velocities by the inverse Poincaré metric $\sqrt{g^{\theta\theta}(z)} = z$.

`run_holographic_ads_sampler` in `holographic_ads_cft.py` runs 128 particles over $L = 24$ deterministic radial slices $z_k = z_{\text{IR}}(z_{\text{UV}}/z_{\text{IR}})^{k/L}$ from $z_{\text{IR}} = 2.15$ to $z_{\text{UV}} = 0.28$, with effective inverse temperature $\beta_k = (z_k^{-2} - z_{\text{IR}}^{-2}) / (z_{\text{UV}}^{-2} - z_{\text{IR}}^{-2})$. At seven fixed deterministic checkpoints $k \in \{3, 6, 9, 12, 15, 18, 21\}$ it applies single-uniform systematic resampling and accumulates the incremental normalizing factor. Every slice runs 2-step leapfrog HMC with step size $\epsilon_k = 0.52\, z_k$, and every third slice proposes an antipodal reflection $\theta' = -\theta$.

## Tricks

- Strict non-adaptivity preserves exact `T0` unbiasedness: unlike ESS-adaptive SMC (whose data-dependent stopping times and $\Delta\beta$ steps introduce $O(1/N)$ bias into $\hat Z$), both the schedule $\{\beta_k\}$ and the resampling checkpoints $\{3, 6, \dots, 21\}$ are fixed ahead of time. By Del Moral's Feynman-Kac martingale theorem, $\mathbb E[\hat Z] = Z_{\text{true}}$ holds identically at $N = 128$.
- Scaling $\epsilon_k = 0.52\, z_k$ matches the local spatial scale of $\pi_{z_k}$ from $\epsilon_0 \approx 1.12$ at the IR start down to $\epsilon_{24} \approx 0.146$ at the UV boundary, maintaining high HMC acceptance across an $8\times$ scale contraction with no online tuning.
- Antipodal initialization $(+z_i, -z_i)$ and periodic origin inversions $\theta' = -\theta$ ($\pi_{\text{IR}}(-\theta) = \pi_{\text{IR}}(\theta)$) balance opposing dipole and quartet modes at low cost (7,296 total calls per replicate, under the 8,000 cap).

## Guarantees

| | |
| :--- | :--- |
| In theory | $\mathbb E[\hat Z] = Z_{\text{true}}$ exactly in finite samples ($N = 128, L = 24$). Self-normalized posterior expectations and resampled draws are consistent as $N \to \infty$ (with $O(1/N)$ ratio bias at finite $N$, as in all self-normalized SMC). |
| Where it can break | Fixed scales $z_{\text{IR}} = 2.15$ and $z_{\text{UV}} = 0.28$ assume the target's modes lie within radius $\sim 4$ of the origin and have UV widths around $0.15$–$0.5$. Modes centered at distance 20 or widths of $10^{-3}$ would outrun the fixed radial range, inflating the variance of $\hat Z$. Origin reflection $\theta' = -\theta$ also rejects when modes are offset far from symmetric positions around 0. |
| What the harness checks | 8 independent replicates per target, `check_unbiased_z(rep_log_z, true_log_z, tol_sigma=3.5)` in $Z$-space on every target, 128 finite particles and normalized weights per replicate, $\le 8{,}000$ evaluations per replicate, pooled resampled SWD $\le 3.0$ and mean error $\le 3.0$, total wall time $\le 12$ s. |
| Measured | Held-in: mean ESS ratio 0.755, $\log Z$ RMSE across 8 replicates 0.166 nats, SWD 0.210. Held-out: ESS ratio 0.688, $\log Z$ RMSE 0.177 nats, SWD 0.079. All four targets pass `check_unbiased_z`. Wall time 1.39 s (for 32 total solver runs). |

## Good to know

- Targets have non-zero analytical $\log Z \in \{-2.40, -1.85, +1.60, +2.35\}$ so a solver returning $\log \hat Z \approx 0$ fails `check_unbiased_z` immediately.
- Calling the reflection $\theta' = -\theta$ a "Ryu-Takayanagi bulk geodesic" refers to the endpoints of the Poincaré semicircle geodesic symmetric about the origin; the move is a direct jump between the boundary endpoints and does not integrate along the continuous bulk arc.

## Files

- `holographic_ads_cft.py`: hyperbolic radial schedule, $z_k$-scaled HMC, antipodal reflection and fixed-checkpoint Feynman-Kac product (`run_holographic_ads_sampler`). Editable.
- `harness.py`: four UV-sharp multimodal targets with non-zero $\log Z$, 8-replicate `T0` unbiasedness audit, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
