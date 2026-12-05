# 73 · Optical eikonal / Snell's-law ray-tracing samplers

Event-driven Hamiltonian ray-tracing MCMC for piecewise-smooth targets whose log density has kinks. The sampler learns an oriented refractive surrogate from gradient probes, traces exact analytic arcs with refraction across the kink interfaces, and Metropolis-corrects every ray against `target.log_prob`.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Score 382.78 held-in / 745.21 held-out (baseline 1.62 / 0.86) |
| Score | Minimum split-ESS per 1000 target calls minus 0.5 times SWD, averaged over targets. Higher is better |

## The idea

Where $\log p$ has a kink, the gradient jumps across an interface. Standard leapfrog steps straddle that jump with the force from one side only, turning energy error into first order and forcing small step sizes. An event-driven ray integrator locates each crossing analytically, carries the momentum continuously across the interface while the force flips sign, and integrates the remaining trajectory time on the other side.

`sample_eikonal_ray` in `eikonal_ray.py` first runs `_find_mode` (diminishing-step subgradient ascent with backtracking) and `_tomography` to probe the gradient field around the mode. Along each principal coordinate $u_j = (R^T (q - m))_j$, the surrogate potential is $U_{\text{surr}}(u) = \sum_j (|u_j| / s_j + \frac{1}{2} a_j u_j^2)$.

When the gradient-norm coefficient of variation is below 0.02 (piecewise-affine Laplace media), `_tomography` refines the gradient covariance $\text{Cov}(g) = R\,\text{diag}(1/s^2)\,R^T$ with 4096 probes and runs `_ray_hmc` with $a_j = 0$. Each coordinate follows exact parabolic arcs in `_ray_flow_1d_affine` with closed-form quadratic crossing times at $u_j = 0$.

When the gradient norm varies (curved nonsmooth media such as `sharp_ridge_6d`), `_curved_eikonal_mixture` runs a coordinate-slice warm-up (`_slice_warmup`), fits per-axis kink rates $1/s_j$ and curvatures $a_j$ from 64 gradient probes in `_fit_curved_medium`, and runs an exact random-scan mixture of two Metropolis kernels: 70% event-driven harmonic-kink ray HMC via `_ray_flow_1d_general` (shifted harmonic arcs with closed-form $\arccos$ crossing times at $u_j = 0$) and 30% elliptical multivariate Student-$t$ independence Metropolis ($\nu = 8$).

## Tricks

- `_ray_flow_1d_general` solves $U(u) = |u|/s + \frac{1}{2} a u^2$ analytically to machine precision, conserving surrogate energy and time reversibility to $< 10^{-13}$ across up to 256 refraction events per coordinate.
- Because the surrogate flow is an exact symplectic involution, each ray proposal needs only one `target.log_prob` call (no gradients during sampling).
- Trajectory lengths are jittered uniformly by $\pm 25\%$ around `_RAY_TIME = 3.0` (1.4 on curved media) to avoid periodic resonances.
- The multivariate Student-$t$ kernel draws $z = \mathcal{N}(0, I_d) / \sqrt{\chi^2_\nu / \nu}$ so the proposal matches its exact elliptical log density `logq`.
- `_find_mode` uses backtracking subgradient ascent from zero so shifted modes do not break tomography.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both `_ray_flow_1d_general` HMC and the elliptical Student-$t$ independence step satisfy exact Metropolis-Hastings detailed balance against `target.log_prob`. Their 70/30 random-scan mixture leaves the true target invariant (`T2`). |
| Where it can break | On curved ridges that bend away from any linear coordinate hyperplane, the separable harmonic-kink surrogate has lower acceptance than on rotated Laplace targets, and slice warm-up plus Student-$t$ proposals lose efficiency in high dimension. |
| What the harness checks | At most 50,000 target calls per target. No NaNs. SWD $\le 0.5$ and mean error per $\sqrt{d} \le 0.25$ against 1024 reference draws. Wall time $\le 10$ s. |
| Measured | Held-in ESS per 1000 calls is 382.85 (SWD 0.1275). Held-out ESS per 1000 calls is 745.30 (SWD 0.1726). Wall time is 4.25 s. Per-target calls are 16,101 on `laplace_aniso_8d` and `laplace_rotated_12d`, and 27,605 on `sharp_ridge_6d`. |

## Good to know

- Tomography and mode finding require first-order (sub)gradients via `target.value_and_grad`. Sampling steps use only `target.log_prob`.
- The held-in targets are `laplace_aniso_8d` (axis-aligned Laplace, scales 0.4 to 2.5) and `sharp_ridge_6d` ($|x_0 - x_1^2| / 0.25$ ridge with a Gaussian envelope). The held-out target is `laplace_rotated_12d`.
- The `sharp_ridge_6d` reference draws in `harness.py` come from sampling-importance-resampling with 20,000 proposals, so the reference has small Monte Carlo error.
- This is a local/semi-global MCMC sampler and returns no $\log Z$ estimate.

## Files

- `eikonal_ray.py`: tomography, analytic harmonic-kink ray integrator, and MCMC sampler.
- `harness.py`: sharp-interface targets, tightened `T2` gates, and scoring.
- `program.md`: the research brief.
- `results.tsv`: recorded runs (prior rows with the Student-$t$ proposal mismatch are marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
