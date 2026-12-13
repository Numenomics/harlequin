# 92 · Lanczos pseudo-marginal MCMC

Matvec-only correlated pseudo-marginal MCMC for Gaussian-process hyperparameters that replaces exact Cholesky log-likelihoods with Schur-deflated Block-Lanczos CG and a strictly positive, unbiased Gaussian-integral determinant estimator.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.790 held-in / 0.731 held-out (baseline 0.213 / 0.099) |
| Score | Mean minimum ESS per 1000 matvecs minus 0.5 times mean SWD, higher is better |

## The idea

Evaluating a Gaussian-process marginal likelihood requires $y^\top K(\theta)^{-1} y$ and $|K(\theta)|^{-1/2}$. Exact Cholesky factorization costs $O(n^3)$ time and is metered at $n_{\text{obs}}$ matvecs per call in `harness.py`. Plugging a noisy log-likelihood estimate directly into $\exp(\hat\ell)$ inside Metropolis-Hastings introduces Jensen bias, while calling `target.log_prob` breaks the matvec-only constraint.

`unbiased_gp_log_likelihood` in `lanczos_pm_mcmc.py` constructs a strictly positive, unbiased likelihood estimator $\hat L(\theta, Z) > 0$ using `target.matvec(theta, V)` only (`exact = 0`):

1. **Deterministic Block-Lanczos Schur deflation**: given $\theta$ and a frozen sketch matrix $S_0$ (independent of the auxiliary probes $Z$), Block Lanczos on $[y, S_0]$ builds an orthonormal Krylov basis $V_r \in \mathbb{R}^{n \times r}$ and $W_r = K(\theta) V_r$ via `target.matvec`. The exact Schur-complement identities split $K(\theta)$ into the small $r \times r$ projected matrix $A = V_r^\top W_r$ and the well-conditioned Schur complement $S = P_\perp (K - W_r A^{-1} W_r^\top) P_\perp$:
   $$|K|^{-1/2} = |A|^{-1/2} |S|^{-1/2}, \qquad y^\top K^{-1} y = y_1^\top A^{-1} y_1 + \tilde y_\perp^\top S^{-1} \tilde y_\perp.$$
2. **Machine-precision quadratic form**: full-reorthogonalized Lanczos on $S x = \tilde y_\perp$ (with an $O(1)$ incremental $LDL^\top$ tridiagonal recurrence) verifies the exact residual norm $\beta_k |z_k| \le 10^{-12} \|y\|$ and terminates exactly within $n - r$ steps even under extreme ill-conditioning.
3. **Strictly positive unbiased determinant estimator**: for any $\alpha > 0$ chosen deterministically from $(\theta, S_0)$ via a 2-step Lanczos estimate on $S$, and $M = 4$ standard normal probes $z_j \sim \mathcal{N}(0, I_n)$ projected onto $\operatorname{range}(V_r)^\perp$ as $u_j = \alpha^{-1/2} P_\perp z_j$,
   $$X_j = \alpha^{-(n - r)/2} \exp\!\left(-\tfrac{1}{2}\left(u_j^\top S u_j - \|P_\perp z_j\|^2\right)\right) > 0$$
   satisfies $\mathbb{E}_{z_j}[X_j] = |S|^{-1/2}$ identically by the Gaussian integral, with zero Jensen bias and zero truncation bias. Averaging $M$ probes gives $\hat L(\theta, Z) > 0$ with $\mathbb{E}_Z[\hat L(\theta, Z)] = L(\theta)$.
4. **Correlated pseudo-marginal MCMC**: `run_chains` evolves $(\theta, Z)$ jointly with symmetric Gaussian proposals on $\theta$ and $\mathcal{N}(0, I)$-reversible Crank-Nicolson updates $Z' = \rho Z + \sqrt{1 - \rho^2}\,\eta$ ($\rho = 0.95$).

## Tricks

- Rank-revealing SVD fallback inside `_orthonormal_block` plus double BLAS reorthogonalization keeps $\|V_r^\top V_r - I_r\|_\infty \le 10^{-15}$ even on low-numerical-rank kernels (long lengthscales), while well-conditioned blocks take a single-QR fast path.
- Deflating the top $r \ge 36$ Krylov modes (`_BLOCK_SIZE = 12`, `_INIT_BLOCKS = 3`, plus up to 2 deterministic extra blocks if the 2-step Schur condition number exceeds 3.2) compresses the residual spectrum of $S$ near the GP noise floor.
- Storing auxiliary probes $Z \in \mathbb{R}^{n \times M}$ in ambient space and applying the basis-invariant projector $P_\perp(\theta) = I - V_r(\theta) V_r(\theta)^\top$ avoids Krylov basis sign-flip discontinuities across proposals.
- All 4 chains run in lockstep during warmup (`n_warmup = 150`) to estimate a pooled regularized covariance matrix at steps 50 and 100, then freeze `(chol, scale, rho, S0)` strictly before production sampling.

## Guarantees

| | |
| :--- | :--- |
| In theory | Because $V_r(\theta)$, $A(\theta)$, $S(\theta)$, and $\alpha(\theta)$ depend only on $(\theta, S_0)$ and not on $Z \sim \mathcal{N}(0, I)$, $\hat L(\theta, Z) > 0$ is strictly positive and satisfies $\mathbb{E}_Z[\hat L(\theta, Z)] = L(\theta)$ identically. With `(chol, scale, rho, S0)` frozen before production sampling, correlated pseudo-marginal MH leaves the exact GP posterior $\pi(\theta)$ invariant (`T2`). |
| Where it can break | On short-lengthscale or very noisy targets where $S$ retains a wide eigenvalue spread past $r = 70$, the Gaussian-integral determinant variance grows if $\alpha \ge 2 \lambda_{\min}(S)$, which can cause chains to stick even though the estimator remains unbiased. |
| What the harness checks | Zero NaNs and draws within $\pm 10^6$. SWD at most 1.0, mean error at most 0.5 per $\sqrt d$, and relative standard-deviation error at most 0.35 against exact Laplace-Student-t IS reference draws. At least one `target.matvec` call, zero `target.log_prob` Cholesky calls (`exact = 0`), at most 400,000 matvecs per target, and total wall time at most 10 s. |
| Measured | Held-in: 0.808 ESS per 1000 matvecs, mean SWD 0.0364, 85,550 matvecs (score 0.790). Held-out: 0.741 ESS per 1000 matvecs, SWD 0.0212, 80,319 matvecs (score 0.731). Zero exact Cholesky calls (`exact = 0`). Analytical $\log \mathbb{E}_Z[\hat L]$ matches extended-precision Cholesky to $1.3 \times 10^{-12}$ on `gp_spatial_96` at $\theta = [2, 0]$, $5.0 \times 10^{-8}$ on `gp_spatial_3p_112` at $\theta = [-0.8, 4, -4.2]$, and $5.0 \times 10^{-4}$ on `gp_spatial_3p_112` at $\theta = [4, 4, -5]$ ($\kappa(K) = 2.3 \times 10^9$). Wall 7.0 s to 8.5 s. |

## Good to know

- `harness.py` uses spatial RBF GP targets with $n_{\text{obs}} = 96$ and $128$ (2D held-in: log length scale, log signal scale) and $n_{\text{obs}} = 112$ (3D held-out: adding log noise scale) under a $\mathcal{N}(0, 1.2^2)$ prior.
- Exact reference draws in `harness.py` come from 3,000-draw Laplace-Student-t ($\nu = 5$) importance sampling using exact Cholesky.
- The sampler uses a zeroth-order matvec oracle (`target.matvec` and `target.log_prior` only; zero `target.log_prob` calls).
- Scope is local correlated pseudo-marginal RWMH around the posterior mass.

## Files

- `lanczos_pm_mcmc.py`: the matvec-only Schur-deflated Block-Lanczos correlated pseudo-marginal MCMC sampler.
- `harness.py`: the spatial GP targets, matvec accounting, reference sampler, gates, and scoring.
- `program.md`: the project brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
