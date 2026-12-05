# 84 · Krylov-Magnus exponential symplectic HMC

This project implements a matrix-free Krylov-Magnus exponential symplectic HMC sampler that integrates stiff local harmonic modes analytically via a rank-12 Lanczos subspace built from metered Hessian-vector products, while stepping only the nonlinear residual with symmetric Strang kicks. It runs the same exponential symplectic kernel across all five targets under per-chain `MeteredTarget` accounting with exact Metropolis-Hastings detailed balance.

| | |
| :--- | :--- |
| Output | 4 parallel MCMC chains of 400 draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact via Metropolis-Hastings detailed balance |
| Status | Implemented. Score -3.010282 held-in / 4.171044 held-out (honest MeteredTarget baseline -2.845400 / 2.331400) |
| Score | `mean(min_ess / grad_evals * 1000) - 0.5 * mean(swd)`, higher is better |

## The idea

Explicit leapfrog HMC is step-size limited by the stiffest curvature eigenvalue of the target potential. Exponential symplectic HMC splits the whitened potential `U_tilde(z) = -log p(mu + ims * z)` into a quadratic harmonic reference `U_krylov(z)` and a nonlinear residual `R(z) = U_tilde(z) - U_krylov(z)`.

`run_chains` in `krylov_magnus_hmc.py` runs three phases. First, `_stage1_warmup` runs 100 steps of diagonal-mass leapfrog HMC across 4 chains to locate the typical set and estimate the pooled mean `mu` and diagonal scale `ims`. Second, `_build_lanczos_subspace` runs `m = min(dim, 12)` steps of symmetric Lanczos iteration with full modified Gram-Schmidt reorthogonalization on the whitened negative-Hessian operator `v -> -ims * HVP(mu, ims * v)`, using exactly `m` metered calls to `jax.jvp(counted_target.grad_log_prob, (mu,), (ims * v,))` and an `O(m^3)` eigendecomposition of the `m x m` tridiagonal matrix `T`. This produces `m` orthonormal Ritz vectors `V_m`, positive Ritz curvatures `lam`, and an orthogonal-complement curvature `lam_perp`. Third, `_stage2_and_sample` adapts the exponential step size over 100 steps of dual averaging (targeting 0.75 acceptance), freezes all parameters, and draws 400 exact MH samples per chain using `_make_krylov_flow` with `N_SUB_EXP = 6` Strang substeps. Each substep applies half-kicks from `residual_force` bracketing the exact `O(m d)` analytic harmonic rotation `exp_flow`.

## Tricks

- `_build_lanczos_subspace` computes the top `min(dim, 12)` stiff Ritz pairs matrix-free in `O(m d)` time without forming a dense `d x d` Hessian or running `O(d^3)` eigendecomposition.
- `exp_flow` uses `jnp.where(w > 1e-6, jnp.sin(dt * w) / w, dt)` so zero-curvature or non-convex directions smoothly reduce to exact free-particle drift without division by zero.
- Per-substep i.i.d. uniform jitter `dts = eps * (1 + 0.35 * (2*u - 1))` forms an exact involutive mixture of reversible symplectic kernels and breaks harmonic-oscillator U-turn resonances.
- `harness.py` wraps every target in `MeteredTarget` from `shared.gates`, metering `jax.vmap` calls per chain and charging every Lanczos HVP call honestly.
- All adaptation (`mu`, `ims`, `V_m`, `lam`, `eps_fixed`) finishes before the 400-draw sampling scan, keeping the Markov kernel strictly time-homogeneous.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each Strang substep composes exact Hamiltonian flows (symplectic, volume-preserving, time-reversible), and i.i.d. per-substep times are symmetric under time reversal. Standard MH accept/reject gives exact detailed balance for the target posterior on every target. |
| Where it can break | High-dimensional targets with many more than 12 stiff eigenvalues (such as `ill_cond_gaussian_100d`) leave residual stiffness in the orthogonal complement, limiting step size. Strongly varying curvature (such as Neal's funnel neck) makes a single global `mu` reference less accurate. |
| What the harness checks | Zero NaNs, shape `(4, 400, dim)`, `gate_tunable_stability`, `gate_asymptotic_exact` (SWD `< 25.0` on funnels, `< 5.0` otherwise, scaled mean error `< 3.5`), `MeteredTarget` budget `<= 150,000` calls per target, and wall time `<= 25.0s`. |
| Measured | Held-in `ess/1k` 0.369 (baseline 0.314), SWD 6.7595. Held-out `ess/1k` 8.548 (baseline 6.533), SWD 8.7534. Wall time 16.91 s. |

## Good to know

- The method requires both first-order gradients (`value_and_grad`) and forward-mode Hessian-vector products (`jax.jvp` of `grad_log_prob`).
- Earlier rows in `results.tsv` were recorded under `CountedTarget` before `custom_vmap` metering and used dense `jax.hessian` plus a leapfrog fallback; those rows are marked `discard`, and a fresh honest `MeteredTarget` baseline is recorded for comparison.
- Held-in `ess/1k` beats the honest baseline (0.369 vs 0.314), while held-in SWD is slightly higher (6.7595 vs 6.3190) due to funnel variance. Held-out improves both `ess/1k` (8.548 vs 6.533) and overall score (4.171044 vs 2.331400).

## Files

- `krylov_magnus_hmc.py`: matrix-free Lanczos Krylov-Magnus exponential symplectic HMC (`run_chains`).
- `harness.py`: 5 benchmark targets under `MeteredTarget`, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (legacy undercounted rows marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
