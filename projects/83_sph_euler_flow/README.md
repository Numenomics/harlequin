# 83 · Compressible Euler-Poisson / SPH fluid samplers

This project transports 128 particles to an ill-conditioned posterior using an anisotropic smoothed particle hydrodynamics (SPH) pressure-gradient flow. `run_sph_euler_flow` preconditions both the target score and a momentum-conserving symmetric SPH pressure force by an exponential moving average of the particle covariance, then integrates the flow with RMSprop-scaled momentum.

| | |
| :--- | :--- |
| Output | A set of 128 interacting particles, scored as draws (`mcmc_stream`) |
| Exactness tier | `T3`, tunable bias |
| Status | Implemented. Score -0.206302 held-in / -0.549747 held-out (baseline -0.677590 / -1.505442) |
| Score | Minus the mean over targets of SWD + RMSE of the marginal variances, higher is better |

## The idea

A deterministic particle flow needs an attraction toward high posterior density and a repulsion that spreads particles across the support. Isotropic SVGD uses one scalar bandwidth, so it misestimates spread when target variances differ by two orders of magnitude across rotated axes.

`run_sph_euler_flow` in `sph_euler_flow.py` treats the 128 particles as an isothermal compressible fluid in whitened coordinates. At each of 300 steps, `_safe_cov` estimates the regularized particle covariance and blends it into an exponential moving average `H`. Particles are whitened by the Cholesky factor `L` of `H`, and a Gaussian SPH kernel `k` estimates local density `rho_i = sum_j k_ij` with smoothing length `h2` set by a fixed target neighbor count (`n_ngb = 8.0`). The symmetric isothermal pressure force `-sum_j (1/rho_i + 1/rho_j) grad W_H(x_i - x_j)` combines with the target score `grad_lp`, both preconditioned by `H`. An underdamped momentum update advances the particle positions.

## Tricks

- `h2` is set to `median(sq_dist) / (2 * log(n_particles / n_ngb))` with `n_ngb = 8.0` and clipped to `[0.25, 12.0]`, keeping the bulk self-term `k_ii = 1` moderate while damping repulsion on isolated tail particles.
- The symmetric SPH pressure weights `w = k / rho + k / rho.T` conserve total pairwise momentum and introduce zero net drift on the ensemble mean, so the flow is translation-invariant and works on shifted targets.
- A Gaussian KDE deconvolution factor `1 / (1/(1+h2) + h2/(1+h2+h2^2))` compensates for kernel smoothing attenuation without any dimension-tuned constants.
- `cov_ema` smooths `_safe_cov(x)` with `ema_beta = 0.2`, mixing 5% scaled identity and `1e-4` diagonal jitter so `L = cholesky(H)` stays conditioned across all 300 steps.
- Per-coordinate RMSprop scaling (`lr = 0.08`, linear annealing down by 20% over 300 steps) combined with momentum (`mu_mom = 0.6`) damps oscillation along stiff directions.

## Guarantees

| | |
| :--- | :--- |
| In theory | The continuous-time Wasserstein gradient flow of KL divergence converges to the target density. With 128 finite particles, a finite Gaussian kernel, and 300 discrete momentum steps, the final empirical measure has finite-particle and kernel bias. |
| Where it can break | Strongly multimodal targets with separated modes (a single global covariance `H` does not match local mode geometry) or very heavy-tailed targets where sample covariance fluctuates. |
| What the harness checks | Strictly 128 particles, at most `128 * 300 = 38,400` gradient evaluations per target, no NaNs, every coordinate within `[-1000, 1000]`, and wall time `<= 10s`. There is no accuracy gate. |
| Measured | SWD 0.135 held-in and 0.279 held-out. Variance RMSE 0.072 held-in and 0.271 held-out. Wall time 2.55 s. |

## Good to know

- The method needs first-order gradients (`value_and_grad_batch`) at all 128 particles on every step. It does not produce importance weights or a normalizing constant estimate.
- The only hard gates check particle shape, evaluation budget, finite coordinates, and wall time.
- The harness targets are rotated ill-conditioned Gaussians in 8D, 12D, and 16D (eigenvalues from 0.03 to 6.0) and a rotated 8D Student-t with 5 degrees of freedom.
- Pairwise distance and kernel evaluation cost `O(N^2 D)` per step, which stays fast at `N = 128`.

## Files

- `sph_euler_flow.py`: anisotropic SPH Euler particle flow (`run_sph_euler_flow`).
- `harness.py`: ill-conditioned targets, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
