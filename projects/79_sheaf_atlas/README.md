# 79 · Cech-nerve / sheaf-glued local atlas posteriors

A tractable density for curved posteriors (rings, bananas, and general curved ridges). The code probes the target for radial symmetry or additive blocks, builds polar or shear-warped chart atlases when those structures hold, and glues overlapping Cech-nerve local tangent-space charts on general manifolds.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.986041 held-in / 0.984432 held-out, baseline -0.130190 / -0.135157 |
| Score | Mean IS-ESS fraction $- 0.2 \times$ mean SWD, higher is better |

## The idea

A single Gaussian cannot cover a thin ring or a curved banana ridge. Local coordinate warps straighten structured manifolds (polar coordinates for a ring, a shear $z = v - g(u)$ for a 2-D banana), while general curved manifolds need overlapping local tangent-space charts glued into a normalized global density.

`fit_and_sample_sheaf_atlas` in `sheaf_atlas.py` picks one of three branches from target queries alone. If `_is_radial` detects constant $\log p$ across 8 random directions at one radius and a radial rise above 3, `_radial_atlas` builds a polar shell atlas. Otherwise `_mode` runs 3-start L-BFGS-B, `_hessian` computes the finite-difference negative Hessian (precision matrix), and `_blocks` groups coupled coordinates and checks additive factorization on 10 perturbations. When additive blocks exist, `_product_atlas` builds 1-D charts on 1-D blocks, `_block_atlas_2d` on 2-D blocks, and `_block_atlas_nd` on blocks of dimension 3 or higher. When no factorization holds, `_cech_tangent_atlas` builds an overlapping Cech-nerve local tangent-space atlas directly in $\mathbb{R}^d$.

## Tricks

- `_radial_atlas` evaluates $\log p$ along a radial grid, adds the polar Jacobian $(d-1)\log r$, fits 16 overlapping 1-D Gaussian charts by weighted EM, and truncates the mixture to $r > 0$ using the exact Gaussian CDF.
- `_block_atlas_2d` traces the ridge $v^*(u) = \arg\max_v \log p$ by Newton steps, fits a quadratic $g(u)$, and checks whether $\log p(u, g(u) + z) = A(u) + B(z)$ on a $41 \times 21$ grid. When it decouples, unit-Jacobian shear coordinates split into two 1-D charts (`_fit_1d_chart`). Otherwise `_fit_cech_tangent_charts` glues overlapping 2-D tangent charts.
- `_cech_tangent_atlas` and `_block_atlas_nd` invert the true precision matrix `h = _hessian(target, mu)` with `std = 1.0 / sqrt(clip(vals, 1e-3, 1e4))`, draw a 50/50 defensive Gaussian and multivariate Student-t ($\nu = 4$) pilot, and weight pilot points by exact importance weights `lp - log_q_prop`.
- `_fit_cech_tangent_charts` seeds $K$ manifold anchors by whitened k-means++, computes local tangent-aligned covariances within each Cech ball, checks the pairwise Cech-nerve overlap matrix $O_{jk} = \exp(-\frac{1}{2}(c_j - c_k)^\top (\Sigma_j + \Sigma_k)^{-1}(c_j - c_k))$, inflates any chart with max overlap below 0.15, and runs two rounds of importance-weighted EM so the final global `log_q` is exact and normalized.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every branch returns i.i.d. draws and an exact normalized global `log_q`. With $q > 0$ wherever $p > 0$, self-normalized importance sampling is asymptotically exact as sample count grows. |
| Where it can break | The structure probes use finite samples (8 directions for radial symmetry, 10 perturbations for block additivity). A target that fools a probe or has disconnected modes outside the Laplace/Student-t pilot can lose mass and degrade importance weights. |
| What the harness checks | Zero NaNs, wall time $\le 10$ s, at most 50,000 target calls per target, and `gate_asymptotic_exact` with SWD $\le 6.0$ and scaled mean error $\le 6.0$ on unweighted draws from $q$. |
| Measured | IS-ESS fraction 1.000 on both splits. Mean Pareto $\hat k$ 0.46 held-in and 0.24 held-out. Mean SWD 0.070 held-in and 0.078 held-out. Wall time 0.30 s. All gates pass. |

## Good to know

- Requires a first-order oracle (`log_prob_batch` and `value_and_grad`).
- On the four harness targets, `ring_4d` and `ring_6d` take `_radial_atlas`, and `rosenbrock_10d` and `rosenbrock_6d` take `_product_atlas` with 2-D quadratic shear warps. General coupled targets of dimension 3 or higher exercise `_block_atlas_nd` or `_cech_tangent_atlas`.
- The ring reference draws in `harness.py` omit the $r^{d-1}$ polar Jacobian when sampling radii, so their radii are slightly smaller than the true target density; `_radial_atlas` includes $r^{d-1}$, which accounts for part of the ring SWD.
- Exploration scope is local around the discovered modes for `_cech_tangent_atlas` and global along the discovered radial or block-factorized coordinates for the structured branches.

## Files

- `sheaf_atlas.py`: structure probes, radial and product atlases, Cech-nerve local tangent-space atlas, and `fit_and_sample_sheaf_atlas`.
- `harness.py`: ring and Rosenbrock targets, reference draws, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs, with the superseded run marked `discard`.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
