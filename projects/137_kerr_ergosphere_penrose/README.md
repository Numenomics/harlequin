# 137 · Kerr ergosphere frame-dragging and Penrose superradiance MCMC

An MCMC sampler for thin, high-aspect-ratio orbital rings and vortex manifolds. After a short warmup identifies 2D ring planes, it combines a reversible Cayley-discretized Lense-Thirring momentum rotation inside HMC with random-angle azimuthal rotations in the detected planes.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 144.42 held-in / 112.05 held-out, baseline 0.544 / 0.692 |
| Score | Mean over targets of `min_ess_per_1k_evals - 1.5 * swd`, higher is better |

## The idea

On a narrow circular ring of radius $R \approx 2.5$ and radial thickness $\sigma_r \approx 0.14$ (circumference-to-width ratio $> 100$), standard curl-free leapfrog trajectories move in straight chords that immediately hit the steep radial wall and richochet in small zig-zags around the ring. Around a spinning Kerr black hole, frame-dragging (the Lense-Thirring effect) introduces a divergence-free gyroscopic Lorentz/Coriolis force perpendicular to velocity that bends trajectories along circular orbits without changing kinetic energy.

`run_kerr_ergosphere_sampler` in `kerr_ergosphere_sampler.py` runs a 70-step warmup chain (`2,100` calls) and flags consecutive coordinate pairs $(x_{2m}, x_{2m+1})$ with sub-Gaussian marginal kurtosis ($< 2.45$) or elevated variance as active orbital planes, freezing their estimated radii $R_m$ and coordinate scales. During sampling, 10 chains carry an auxiliary spin chirality $s_c \in \{-1, +1\}$ and alternate two reversible moves: a 3-step Strang-split HMC kernel that rotates planar momentum at the position midpoint by the orthogonal Cayley map $(I - a J)^{-1}(I + a J)$ with radially localized drag rate $\omega(r) = \omega_{\text{Kerr}} R_m^2 / (r^2 + 0.35 R_m^2)$, and a Metropolis-Hastings azimuthal rotation $R(\Delta\phi)$ ($\Delta\phi \sim \mathrm{Unif}(-\pi, \pi)$) in each detected plane.

## Tricks

- Naive Euler discretization of a magnetic/Coriolis force $p' = -\nabla U(q) + s B(q) p$ fails volume preservation and time-reversibility. Applying the closed-form $2\times 2$ Cayley rotation at the position midpoint $q_{1/2}$ preserves $\lVert u \rVert_2^2$ to machine precision, has unit Jacobian determinant, and is an exact involution under $(u, s) \mapsto (-u, -s)$.
- Uniform azimuthal rotations $R(\Delta\phi)$ in the detected ring planes have $\lvert \det R(\Delta\phi) \rvert = 1$ and symmetric proposal density $q(\Delta\phi) = q(-\Delta\phi)$, jumping clean across the ring in one gradient evaluation per step (`> 60%` acceptance even on twisted rings).

## Guarantees

| | |
| :--- | :--- |
| In theory | Plane indices, radii $R_m$ and step scales are frozen after warmup. Both the $(u, s)$-augmented Cayley-Strang HMC kernel and the symmetric $SO(2)$ rotation proposal satisfy detailed balance with respect to $p(x) \times \mathrm{Unif}(\{-1, +1\})$. |
| Where it can break | Warmup plane detection checks consecutive pairs `(0, 1), (2, 3), ...` for sub-Gaussian kurtosis around the origin. If a ring is centered far from the origin or tilted across arbitrary non-paired coordinates, $R(\Delta\phi)$ rotates around $(0, 0)$ out of the ring and rejects, falling back to local HMC. |
| What the harness checks | At least 6 chains, no NaNs, at most 35,000 target evaluations per target, SWD $\le 4.5$ and mean error per $\sqrt D \le 4.5$, wall time $\le 10$ s. |
| Measured | Held-in: `min_ess` per 1,000 calls 144.51, SWD 0.062 (up from 0.986 ESS/1k and 0.295 SWD on baseline HMC). Held-out: 112.11 ESS/1k, SWD 0.039. Wall time 6.52 s. |

## Good to know

- All four benchmark targets center their rings around $(0, 0)$ in plane `(0, 1)` (and `(2, 3)` on the double-vortex targets), with an asymmetric polynomial shear $x_{-1} \mathrel{+}= \tau (x_0^2 - x_1^2)/R^2$ on three of the four targets so planar rotation is not an exact symmetry of $p$ and requires the Metropolis-Hastings test.
- Most of the $120\times$ ESS gain comes from the global azimuthal rotation proposal; the Cayley frame-dragging term mainly improves local radial-tangential acceptance between jumps.

## Files

- `kerr_ergosphere_sampler.py`: kurtosis plane detector, midpoint Cayley Lense-Thirring HMC and azimuthal rotation MH (`run_kerr_ergosphere_sampler`). Editable.
- `harness.py`: four 6D–10D single/double ring and twisted whirlpool targets, budget enforcement, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
