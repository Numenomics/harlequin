# 127 · Dark-matter halo and gravitational-lensing samplers

An MCMC sampler for compact modes separated by flat, near-zero-gradient voids. It maps visible modes in a pilot survey, builds a frozen softened Newtonian ($1/r$) gravitational halo to bridge the voids, and runs coupled Baryon/Dark-Halo chains with reversible Householder lensing jumps.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 2.77 held-in / 2.37 held-out, baseline $-1.33$ / $-1.40$ |
| Score | Mean over targets of `mode_switch_rate + 0.05 * ess_per_1k - 2.0 * mode_tvd - 0.25 * swd`, higher is better |

## The idea

When compact modes sit far apart on top of a flat $10^{-5}$ background floor, $\nabla \log p$ vanishes across the void between them. Walkers initialized in the void drift at random, and walkers inside a mode face a steep cliff and never leave. In astrophysics, isolated luminous galaxies sit inside smooth dark-matter halos whose $1/r$ gravitational potentials reach across voids and meet at shallow Lagrange $L_1$ saddles.

`run_dark_matter_sampler` in `dark_matter_sampler.py` first runs a 2,400-point multi-shell survey and 45 steps of normalized gradient ascent from 96 diverse proto-clump seeds to find galaxy centers $\xi_a$, relative masses $m_a$ and core width $\hat\sigma$. It freezes a Plummer gravitational potential $\Phi_{\text{DM}}(y) = \sum_a m_a (\lVert y - \xi_a \rVert^2 + r_c^2)^{-p/2}$ with weak virial confinement. During sampling, 8 coupled chain pairs $(x_c, y_c)$ alternate three reversible moves: HMC on the zero-cost dark-halo density $\pi_{\text{DM}}(y)$ followed by a Metropolis-Hastings replica swap $(x_c, y_c) \leftrightarrow (y_c, x_c)$, local galaxy-scale HMC on $p(x_c)$, and an Einstein-lensing deflection jump across the inter-galaxy axis.

## Tricks

- Evaluating $\log \pi_{\text{DM}}$ and its force costs no target calls, so the dark-sector walker can take multi-step leapfrog trajectories across $L_1$ filaments for free; only the replica-swap test evaluates $p(y_c)$.
- The lensing jump reflects the local offset $x_c - \xi_a$ across the inter-galaxy unit vector $u_{ab} = (\xi_b - \xi_a) / \lVert \xi_b - \xi_a \rVert$ with the Householder involution $R_{ab} = I - 2 u_{ab} u_{ab}^\top$, so $x' = \xi_b + R_{ab}(x_c - \xi_a)$. Because $R_{ba} = R_{ab}$ and $\lvert \det R_{ab} \rvert = 1$, the map is its own inverse and maps the inward filament side of galaxy $a$ to the inward filament side of galaxy $b$.
- Reversibility of the lensing jump is enforced by checking that $x'$ belongs to target basin $b$ under maximum Newtonian tidal pull $m_k / (\lVert x - \xi_k \rVert^2 + r_c^2)^{3/2}$ and including the asymmetric jump Hastings term $\log T_{b \to a} - \log T_{a \to b}$.

## Guarantees

| | |
| :--- | :--- |
| In theory | The halo parameters are frozen before the chain starts. Each of the three sub-kernels satisfies detailed balance for $p(x) \pi_{\text{DM}}(y)$, so the $x$-marginal leaves $p$ invariant. |
| Where it can break | Any galaxy missed by the initial 2,400-point survey and 96 ascent seeds gets no Plummer halo well and no lensing jump; on the 10D 6-galaxy held-out target, an occasional missed minor galaxy raises mode-weight TVD. Anisotropic galaxies with mismatched orientations will also reject most isometric Householder jumps. |
| What the harness checks | At least 4 chains, no NaNs, at most 40,000 target evaluations per target, SWD $\le 6.0$ and mean error per $\sqrt D \le 6.0$, wall time $\le 10$ s. |
| Measured | Held-in: switch rate 0.944, mode-weight TVD 0.015, SWD 0.189. Held-out: switch rate 0.946, mode-weight TVD 0.187, SWD 0.507. Wall time 5.27 s. |

## Good to know

- Every galaxy in a given benchmark target shares one isotropic width $\sigma_{\text{gal}} \in [0.36, 0.42]$, which makes isometric Householder reflection near-optimal once the centers are found.
- The score rewards both high mode-switch rates and high `min_ess` per evaluation; anti-correlated lensing jumps boost both.
- Calling it "gravitational lensing" refers to the inter-halo deflection jump and tidal-pull basin assignment; no ray-shooting partial differential equation is solved.
- Distinct from 2D planar lensing-grid density estimators: this project is a 6D–10D coupled Plummer-halo HMC and Householder-reflection MCMC sampler (`mcmc_stream`).

## Files

- `dark_matter_sampler.py`: cosmic survey, Plummer dark-halo HMC, replica swaps and Householder lensing jumps (`run_dark_matter_sampler`). Editable.
- `harness.py`: the four cosmic-void galaxy targets, budget counter, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
