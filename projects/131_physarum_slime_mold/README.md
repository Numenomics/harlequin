# 131 · Physarum slime-mold vascular network transport

A tractable-density proposal for thin branched, looped and filamentary posteriors. It settles chemotactic spores onto the ridge, prunes cross-void shortcuts with a *Physarum* Kirchhoff-Poiseuille flow network, and wraps surviving tubes in tangent-aligned Gaussian cylinders.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.305 held-in / $-0.001$ held-out, baseline $-0.371$ / $-0.536$ |
| Score | Mean over targets of `ess_ratio - 0.15 * min(k_hat, 2.0) - 0.5 * swd`, higher is better |

## The idea

Isotropic point Gaussians fit thin 1D ridges poorly: make them wide enough to touch neighbors and they spill most of their volume into empty space; make them narrow and they leave gaps along the filament. When the slime mold *Physarum polycephalum* forages across scattered food patches, protoplasmic shuttle streaming thickens low-resistance corridors along nutrient paths and starves dead-end or cross-void tubes.

`fit_and_sample_physarum` in `physarum_transport.py` inoculates 92 spores and runs 6 per-coordinate clipped gradient-ascent steps so spores drop onto the filament spine while secant differences estimate per-axis transverse widths. After deduplicating up to 68 junctions, it forms a 5-nearest-neighbor candidate graph (capped at 260 edges) and evaluates $\log p$ and $\nabla \log p$ at every edge midpoint to assign hydraulic resistance $R_{ij} = (L_{ij} + 0.08)\exp(1.35\,\Delta_{\text{void}})$. It then runs 40 shuttle-streaming cycles of Kirchhoff pressure solves $L(D/R)p = b$ across batches of 10 distant source-sink pairs, updating conductivities via Tero's feedback law $D \leftarrow (1 - \gamma)D + \gamma \bar Q^\mu / (\kappa^\mu + \bar Q^\mu)$. The top 38 vascular tubes become oriented cylinder Gaussians refined by 10 weighted-EM steps on ~620 pilot draws.

## Tricks

- Per-coordinate clipped chemotaxis (`clip(lr * grad, -cap, cap)`) lets fast Gaussian background axes snap to zero in 4 steps without stalling movement along softer ridge coordinates.
- Midpoint void-drop sensing $\Delta_{\text{void}} = \max(0, \tfrac12(\ell_i + \ell_j) - \ell_{\text{mid}})$ catches chords that cut across the hole of a figure-eight loop or between two branches of a Y-junction, raising their hydraulic resistance before Poiseuille competition starts.
- Empirical-Bayes shrinkage in EM pulls sparse tube means and covariances back toward their geometric segment midpoints and tangent cylinders, preventing single high-weight draws from collapsing a cylinder.

## Guarantees

| | |
| :--- | :--- |
| In theory | The returned mixture has full support on $\mathbb R^D$ (including a 1.5% broad halo) and exact `logsumexp` $\log q$, so importance sampling is consistent. |
| Where it can break | In higher dimensions (such as the 8D double-helix held-out target), 92 spores and 620 calibration draws spread thin across two separate 3D helices, leaving moderate weight tails ($\hat k \approx 0.77$). Disconnected islands with no $k$-NN edge bridging them cannot exchange Poiseuille flux unless at least one source-sink pair stays within the same component (guaranteed here by $10^{-7} I$ Laplacian regularization). |
| What the harness checks | At most 1,600 target evaluations during fit, 1,000 finite draws and finite $\log q$, $\lvert \log \hat Z - \log Z \rvert \le 2.0$, finite Pareto $\hat k$, resampled SWD $\le 2.0$ and mean error $\le 2.0$, wall time $\le 10$ s. |
| Measured | Held-in: IS-ESS 0.431 per draw, Pareto $\hat k$ 0.496, resampled SWD 0.103. Held-out: IS-ESS 0.191, Pareto $\hat k$ 0.769, SWD 0.154. Wall time 1.07 s. |

## Good to know

- The Kirchhoff-Poiseuille loop costs zero target evaluations; all 40 linear solves run on a $\le 68 \times 68$ graph Laplacian in a few milliseconds.
- Each benchmark target is itself a smooth normalized mixture of 18 to 24 short tube segments ($\log Z = 0$), giving exact i.i.d. reference draws without MCMC.
- Distinct from 2D planar-grid slime-mold search: this project solves Kirchhoff-Poiseuille conductances on a 6D–8D continuous graph to shape anisotropic Gaussian tube proposals on $\mathbb R^D$.

## Files

- `physarum_transport.py`: chemotactic spore settlement, midpoint void resistances, Kirchhoff-Poiseuille shuttle streaming and cylinder EM (`fit_and_sample_physarum`). Editable.
- `harness.py`: Y-junction, lemniscate loop, rail-web and double-helix targets, budget counter, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
