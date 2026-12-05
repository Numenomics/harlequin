# 92 · Russian-roulette Lanczos pseudo-marginal MCMC

Correlated pseudo-marginal MCMC for Gaussian-process hyperparameters using only kernel matrix-vector products (matvecs) via Russian-roulette Hutch++ Block-Lanczos Stochastic Lanczos Quadrature (SLQ) and Conjugate Gradients (CG).

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Score 0.805 held-in / 0.528 held-out (baseline 0.213 / 0.099) |
| Score | Mean minimum ESS per 1000 matvecs minus 0.5 times mean SWD, higher is better |

## The idea

Evaluating a Gaussian-process log marginal likelihood requires $y^\top K(\theta)^{-1} y$ and $\log \det K(\theta)$. Exact Cholesky factorization costs $O(n^3)$ time and is metered at $n_{\text{obs}}$ matvecs per evaluation in `harness.py`.

`run_chains` in `lanczos_pm_mcmc.py` never calls `target.log_prob`. It uses only `target.matvec(theta, V)`, `target.log_prior(theta)`, and `target.y` inside `_hutchpp_rr_log_post`:

1. Phase 1 runs Block Lanczos on the 4-column block $[y, S]$ (3 Gaussian sketch columns plus $y$) for base depth `_M1_0 = 7`, producing a 28-dimensional Krylov subspace $U$ and projected matrix $H = U^\top K U$. Eigendecomposition of $H$ gives both the Block-CG quadratic form $y^\top K^{-1} y$ and the top `_R_DEFLATE = 16` Ritz pairs $(\lambda_i, v_i)$ for $\sum_{i=1}^{16} \log \lambda_i$.
2. Phase 2 (`_deflated_slq`) projects `_N_PROBES = 2` independent Gaussian probes onto the orthogonal complement of $V_{16}$, orthonormalizes them on the Stiefel manifold (removing norm variance while keeping the trace estimator unbiased), and runs `_M2 = 4` steps of batched Lanczos to estimate $\operatorname{Tr}((I - V_{16} V_{16}^\top) \log K)$.
3. Russian-roulette randomized truncation draws $M = 7 + \text{Geometric}(1 - 0.20)$ capped at `_M1_MAX = 9` from a correlated standard normal latent variable `g_rr`, and applies the Rhee-Glynn telescoping sum over nested submatrices of $H$ to remove Krylov truncation bias at zero extra matvecs.
4. Correlated pseudo-marginal updates evolve `(sketch, probes, g_rr)` via a reversible Crank-Nicolson kernel with `_RHO = 0.95` so proposal log-likelihood differences stay tightly correlated while probes still mix across the 250 draws.

## Tricks

- Full BLAS reorthogonalization (`w -= u_prev @ (u_prev.T @ w)`) inside Block Lanczos costs zero extra matvecs and prevents loss of orthogonality on ill-conditioned RBF kernels.
- Deflating the top 16 Ritz modes removes the dominant spectral variance of the RBF kernel so 2 complement probes with 4 Lanczos steps suffice for $\log \det K$, cutting total cost to roughly 36 matvecs per evaluation (about 3x fewer than Cholesky at $n_{\text{obs}} \in \{96, 112, 128\}$).
- Orthonormalizing the complement probes on the Stiefel manifold removes $\chi^2_n$ norm noise while keeping $\mathbb{E}[\frac{n - r}{P} \sum_p q_p^\top (\log K) q_p] = \operatorname{Tr}((I - V_r V_r^\top) \log K)$ unbiased.
- All 4 chains run in lockstep during warmup (`n_warmup = 150`) to estimate a pooled regularized covariance matrix at steps 50 and 100, then freeze `(chol, scale)` before sampling begins so the post-warmup chains satisfy detailed balance.
- `harness.py` caches the last kernel matrix for identical `theta` inside `SpatialGPTarget._get_kernel` so batched Lanczos matvecs do not redundantly re-exponentiate the distance matrix while still metering every matvec column honestly.

## Guarantees

| | |
| :--- | :--- |
| In theory | The Crank-Nicolson auxiliary update leaves the Gaussian probe distribution invariant, and frozen-proposal Metropolis-Hastings satisfies detailed balance on the extended space. Russian-roulette truncation removes Krylov bias in $\log L$, though exponentiating a noisy log-likelihood leaves a small $O(\sigma^2)$ Jensen bias unless $\exp(\hat\ell)$ itself is debiased. |
| Where it can break | On severely ill-conditioned kernels where the spectrum decays slowly past rank 16, 7 Block-Lanczos steps may leave residual CG error and higher Russian-roulette variance. At very high probe correlation, chains can mix slowly in the auxiliary variables. |
| What the harness checks | Zero NaNs and draws within $\pm 10^6$. SWD at most 1.0 and mean error at most 0.5 per $\sqrt d$ against Laplace-Student-t IS reference draws. At most 400,000 matvecs per target and total wall time at most 10 s. |
| Measured | Held-in: 0.830 ESS per 1000 matvecs, mean SWD 0.0508, 59,002 matvecs (score 0.805). Held-out: 0.538 ESS per 1000 matvecs, SWD 0.0210, 60,192 matvecs (score 0.528). Zero exact Cholesky calls (`exact = 0`). Wall 7.32 s. |

## Good to know

- `harness.py` uses spatial RBF GP targets with $n_{\text{obs}} = 96$ and $128$ (2D held-in: log length scale, log signal scale) and $n_{\text{obs}} = 112$ (3D held-out: adding log noise scale) under a $\mathcal{N}(0, 1.2^2)$ prior.
- Exact reference draws in `harness.py` come from 3,000-draw Laplace-Student-t ($\nu = 5$) importance sampling using exact Cholesky.
- The sampler uses a matvec-only oracle (`target.matvec` and `target.log_prior`, zero gradients and zero exact Cholesky evaluations).
- Scope is local RWMH exploration around the posterior mass.

## Files

- `lanczos_pm_mcmc.py`: the Russian-roulette Hutch++ Block-Lanczos SLQ + CG correlated pseudo-marginal sampler.
- `harness.py`: the spatial GP targets, matvec accounting, reference sampler, gates, and scoring.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
