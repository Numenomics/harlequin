# 82 · Semi-discrete OT / Laguerre cell samplers

This project builds a tractable proposal density on non-convex and multimodal 4D to 10D targets using a semi-discrete optimal transport (SDOT) Laguerre power diagram. `fit_and_sample_laguerre_sdot` discovers support sites, solves the Kantorovich dual for Laguerre cell potentials `psi`, fits an anisotropic Gaussian to each balanced cell, and returns i.i.d. draws with their exact normalized `log_q`.

| | |
| :--- | :--- |
| Output | i.i.d. draws with exact normalized `log_q` (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact via importance sampling |
| Status | Implemented. Score 0.754147 held-in / 0.476837 held-out (baseline -0.020628 / -0.085990) |
| Score | `mean(ess/M) - 0.2 * mean(swd)`, higher is better |

## The idea

A single global Gaussian or an equal-weight Voronoi mixture wastes proposal mass on non-convex shells and separated modes. Semi-discrete optimal transport partitions space into Laguerre power cells `L_k(psi) = {x : |x - y_k|^2 - psi_k <= |x - y_j|^2 - psi_j}` whose dual potentials `psi_k` shift cell boundaries until each cell carries a prescribed share `nu_k = 1 / K` of the target mass.

`fit_and_sample_laguerre_sdot` in `laguerre_sdot.py` runs one unified pipeline across all targets without target-family branching. `_discover_sites` runs 85 steps of multi-start Adam ascent from 200 Gaussian starts and applies farthest-point filtering (`min_dist = 0.35`, up to `n_cells = 112` sites). On compact mixtures this yields one site per mode; on curved shells it distributes sites around the manifold. A defensive two-scale isotropic mixture draws 4,096 importance-weighted particles, `_laguerre_dual` maximizes the concave Kantorovich dual `Phi(psi)`, and `_fit_cell_gaussians` estimates each cell's mass `w_k`, barycenter `m_k`, and full anisotropic covariance Cholesky factor `L_k`. One adaptive refinement round draws 16,384 particles from the cell mixture inflated by `1.08`, moves sites to cell barycenters, re-solves `_laguerre_dual`, and refits cell covariances. Final draws sample components with `rng.choice(k_cells, p=weights)` and evaluate the exact normalized mixture log-density `_log_gauss_full`.

## Tricks

- Farthest-point filtering after multi-start Adam ascent automatically adapts the number of Laguerre cells to target geometry, using 4 to 6 cells on Gaussian mixtures and up to 112 cells on 6D and 10D rings.
- `_laguerre_dual` scales its subgradient step by the median pairwise squared cost `0.8 * scale / (1 + 0.04 * it)` and centers `psi` to zero mean at every iteration.
- `_fit_cell_gaussians` shrinks each cell covariance toward its isotropic trace by `min(shrink_cap, 0.5 * d / ess_k)` plus `1e-4` diagonal jitter, keeping Cholesky factors positive definite when a cell has low effective sample size.
- Stage 3 inflates Stage 2 Cholesky factors by `1.08` before drawing 16,384 refinement particles so tail regions stay covered during importance reweighting.
- Component indices are drawn with `rng.choice(k_cells, p=weights)` matching `np.log(weights)` in `log_q`, so the proposal density is strictly normalized.

## Guarantees

| | |
| :--- | :--- |
| In theory | The final proposal is a finite mixture of full-covariance Gaussians, so `log_q` is analytically normalized and importance sampling with `log_w = log_p - log_q` is asymptotically exact. |
| Where it can break | Very high-dimensional curved manifolds where 112 flat Gaussian caps cannot cover curvature without dropping ESS, or isolated modes missed by the 200 initial Adam starts. |
| What the harness checks | Exact normalized `log_q` via `|log_z_hat - true_log_z| < 0.75`, zero NaNs, SWD `< 6.0`, scaled mean error `< 6.0`, evaluation budget `<= 50,000` per target, and wall time `<= 10s`. |
| Measured | ESS/M 0.769 held-in and 0.493 held-out. Pareto k-hat -0.02 held-in and 0.17 held-out. SWD 0.073 held-in and 0.079 held-out. Wall time 2.06 s. |

## Good to know

- Fitting uses both `value_and_grad_batch` (for site discovery) and `log_prob_batch` (for importance reweighting), consuming about 38,000 of the 50,000 evaluation budget per target.
- `harness.py` draws ring reference samples from the exact radial marginal proportional to `r^(d-1) exp(-0.5 ((r - R)/sigma)^2)` and checks `log_z_hat` against each target's exact `true_log_z`.
- On `ring_10d`, curved shell geometry limits flat-cell Gaussian ESS to about 0.25 with 112 cells, though Pareto k-hat stays near 0.2 and `log_z` error stays small.

## Files

- `laguerre_sdot.py`: unified Laguerre-Voronoi SDOT proposal (`fit_and_sample_laguerre_sdot`).
- `harness.py`: 4D to 10D GMM and ring targets, normalization and accuracy gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
