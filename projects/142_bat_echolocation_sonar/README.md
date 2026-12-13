# 142 · Bat FM-chirp biosonar glint-tomography densities

A gradient-free importance-sampling proposal for $O(D)$-rotated 8D–10D curved shells and multi-mode clusters under a 1,000-call fit budget. It steers directional rays with $D$-point finite-difference ear stencils, localizes modes along 1D range profiles, isolates the rotated 4D active subspace via SVD of discovered echoes, and fits full $4\times 4$ active-subspace covariances.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.180 held-in / $-0.036$ held-out, baseline $-0.342$ / $-0.354$ |
| Score | Mean over targets of `ess_ratio - 0.15 * min(k_hat, 2.0) - 0.5 * swd`, higher is better |

## The idea

Under a 1,000-evaluation gradient-free budget in 8 to 10 dimensions, isotropic pilot sampling misses off-origin modes and curved meniscus shells (`ESS ~ 1.5%`), while 1D coordinate-axis screening fails whenever the target is rotated obliquely by a dense orthogonal matrix $Q \in O(D)$. Echolocating microbats hunt in 3D without scanning every voxel: they emit a broad search pulse, measure interaural differences across an ear baseline to steer a narrow acoustic beam toward an echo, and send a short frequency-modulated chirp along that 1D line of sight to resolve target range and thickness.

`fit_and_sample_bat_biosonar` in `bat_biosonar.py` emits 160 spherical-shell search pulses and picks 11 separated high-density bearings. At each bearing $x_b$, a $D$-point forward-difference stencil (`11 * D` calls) estimates the $D$-dimensional gradient direction $\hat g_b$ in any rotated frame, and an 8-point chirped range ray $x_b + \tau \hat g_b$ (`88` calls) locks onto the 1D parabolic peak ("glint"). A shorter "feeding buzz" stencil and 5-point range lock (`~160` calls) refines up to 9 distinct glints onto mode centers or curved ridge crests. Taking the SVD of the stacked glint locations and arrival vectors isolates the top 4D rotated active subspace $U_{\text{act}} \in \mathbb R^{D \times 4}$ at zero extra calls, so full $4\times 4$ local Hessians cost only 14 probes per glint (`<= 126` calls) plus $\le 12$ probes for the isotropic ambient width. Midpoint probes bridge adjacent glints along continuous arcs, and the remaining $\sim 280$ calls calibrate mixture weights via AMIS EM.

## Tricks

- Unlike `126_romanesco_phyllotaxis`, every stage here—spherical search, $D$-point gradient stencil, 1D ray range lock, and echo-subspace SVD—is equivariant under orthogonal rotations $Q \in O(D)$ (up to the axis orientation of the small $\delta = 0.04$ finite-difference step).
- Restricting full second-difference Hessian probing to the 4D SVD echo subspace cuts per-glint curvature cost in 10D from $2(10) + \binom{10}{2} = 65$ calls down to $2(4) + \binom{4}{2} = 14$ calls, keeping total fit evaluations under 1,000.
- Testing pairwise midpoints $\tfrac12(\mu_i + \mu_j)$ (`<= 14` calls) distinguishes isolated point modes (deep valley at the midpoint) from a continuous curved meniscus arc (high density at the midpoint, triggering an interpolated bridge lobe).

## Guarantees

| | |
| :--- | :--- |
| In theory | Every mixture component has a positive-definite $D \times D$ covariance and is mixed with a $\ge 2\%$ broad Gaussian floor ($\sigma = 2.45$) under exact `logsumexp` evaluation of $\log q$, guaranteeing consistent importance sampling (`T2`). |
| Where it can break | Forward finite-difference beam steering requires $\log p$ to be locally smooth at scale $\delta = 0.025$–$0.04$; noisy or discontinuous log-densities corrupt $\hat g_b$. The `d_act = 4` SVD cutoff also assumes the non-isotropic mode structure lies in a $\le 4$-dimensional linear subspace; if modes span all 10 dimensions independently, directions 5 through 10 get pooled into a single scalar ambient width $\sigma_{\text{amb}}$. |
| What the harness checks | Gradient-free interface (`allow_grad = False`), at most 1,000 `log_prob` calls during fit, 1,000 finite draws and finite $\log q$, $\lvert \log \hat Z - \log Z \rvert \le 2.0$, finite Pareto $\hat k$, resampled SWD $\le 2.5$ and mean error $\le 2.5$, wall time $\le 10$ s. |
| Measured | Held-in (8D Haar-rotated): IS-ESS 0.292 per draw, Pareto $\hat k$ 0.320, SWD 0.129 (baseline: 0.016 ESS, $\hat k = 1.213$, SWD 0.353). Held-out (10D Haar-rotated): IS-ESS 0.163, Pareto $\hat k$ 0.567, SWD 0.229 (baseline: 0.013 ESS, $\hat k = 1.323$, SWD 0.336). Wall time 0.78 s. |

## Good to know

- "FM-chirp pulse compression" and "binaural pinna steering" refer to 3-point quadratic peak interpolation along 1D range grids and $D$-coordinate forward-difference gradient estimation; no time-domain acoustic wave simulation is performed.

## Files

- `bat_biosonar.py`: spherical search, finite-difference ray steering, parabolic range lock, echo-SVD 4D Hessian tomography, arc bridging and AMIS EM (`fit_and_sample_bat_biosonar`). Editable.
- `harness.py`: four Haar-$O(D)$-rotated 8D–10D multi-glint and curved parabolic meniscus targets, budget enforcement, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
