# 92 · Delayed-acceptance Lanczos MCMC

Exact Delayed-Acceptance MCMC for Gaussian-process hyperparameters that screens proposals with a frozen-probe Hutch++ Block-Lanczos SLQ and CG surrogate using kernel matrix-vector products, then corrects accepted proposals against the exact GP log-posterior.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Score 0.144 held-in / 0.143 held-out (baseline 0.213 / 0.099) |
| Score | Mean minimum ESS per 1000 matvecs minus 0.5 times mean SWD, higher is better |

## The idea

Evaluating a Gaussian-process log marginal likelihood requires $y^\top K(\theta)^{-1} y$ and $\log \det K(\theta)$. Exact Cholesky factorization costs $O(n^3)$ time and is metered at $n_{\text{obs}}$ matvecs per evaluation in `harness.py`. Exponentiating a noisy stochastic log-likelihood estimate directly inside Metropolis-Hastings introduces Jensen bias unless the exponential itself is unbiased.

`run_chains` in `lanczos_pm_mcmc.py` avoids that bias by pairing a deterministic matvec-only Krylov surrogate with exact two-stage Delayed Acceptance (Christen and Fox, 2005):

1. Stage 1 (`_hutchpp_surrogate_log_post`) freezes Gaussian sketch and probe matrices `(S, G)` per chain before sampling. Using only `target.matvec(theta, V)` and `target.log_prior(theta)`, Block Lanczos on `[y, S]` (`_M1 = 6`, 24 Krylov dimensions) computes both the Block-CG quadratic form and the top 20 Ritz modes (`_R_DEFLATE = 20`), while `_deflated_slq` estimates the remaining orthogonal complement with 1 Stiefel-orthonormalized probe and 2 Lanczos steps (26 matvecs total). Stage 1 screens the proposal with $\alpha_1 = \min(1, \exp(\hat\ell(\theta') - \hat\ell(\theta)))$.
2. Stage 2 runs only when Stage 1 accepts. It evaluates `target.log_prob(theta')` and applies the exact delayed-acceptance correction $\alpha_2 = \min(1, \exp((\ell(\theta') - \ell(\theta)) - (\hat\ell(\theta') - \hat\ell(\theta))))$. Because `(S, G)` is frozen before production sampling, $\hat\ell(\theta)$ is a deterministic function of state and $\alpha_1 \alpha_2$ leaves the exact GP posterior invariant.

## Tricks

- Full BLAS reorthogonalization (`w -= u_prev @ (u_prev.T @ w)`) inside Block Lanczos costs zero extra matvecs and prevents loss of orthogonality on ill-conditioned RBF kernels.
- Deflating the top 20 Ritz modes removes the dominant spectral variance of the RBF kernel so Stage 1 costs 26 matvecs (roughly 4x to 5x cheaper than Cholesky at $n_{\text{obs}} \in \{96, 112, 128\}$) while rejecting most bad proposals before Stage 2.
- All 4 chains run in lockstep during warmup (`n_warmup = 150`) to estimate a pooled regularized covariance matrix at steps 50 and 100, then freeze `(chol, scale, S, G)` before production sampling begins.
- `harness.py` caches the last kernel matrix for identical `theta` inside `SpatialGPTarget._get_kernel` so batched Lanczos matvecs do not redundantly re-exponentiate the distance matrix while still metering every matvec column honestly.

## Guarantees

| | |
| :--- | :--- |
| In theory | With `(chol, scale, S, G)` frozen before production sampling, two-stage Delayed Acceptance satisfies exact detailed balance for the true GP posterior with zero Jensen bias and zero Krylov truncation bias. |
| Where it can break | On ill-conditioned kernels whose spectrum decays slowly past rank 20, Stage 1 can mis-rank proposals and trigger extra Stage-2 rejections, lowering effective sample size per matvec. |
| What the harness checks | Zero NaNs and draws within $\pm 10^6$. SWD at most 1.0, mean error at most 0.5 per $\sqrt d$, and relative standard-deviation error at most 0.35 against exact Laplace-Student-t IS reference draws. At least one `target.matvec` call, at most 400,000 matvecs per target, and total wall time at most 10 s. |
| Measured | Held-in: 0.179 ESS per 1000 matvecs, mean SWD 0.0700, 104,888 matvecs (score 0.144). Held-out: 0.155 ESS per 1000 matvecs, SWD 0.0234, 100,952 matvecs (score 0.143). Total Stage-2 exact evaluations across all 3 targets: 1,666 (saving roughly 65% of exact Cholesky calls). Wall 6.11 s. |

## Good to know

- `harness.py` uses spatial RBF GP targets with $n_{\text{obs}} = 96$ and $128$ (2D held-in: log length scale, log signal scale) and $n_{\text{obs}} = 112$ (3D held-out: adding log noise scale) under a $\mathcal{N}(0, 1.2^2)$ prior.
- Exact reference draws in `harness.py` come from 3,000-draw Laplace-Student-t ($\nu = 5$) importance sampling using exact Cholesky.
- The sampler uses a zeroth-order matvec plus exact delayed-acceptance oracle (`target.matvec`, `target.log_prior`, and `target.log_prob` on Stage-1 accepts only).
- Scope is local RWMH exploration around the posterior mass.

## Files

- `lanczos_pm_mcmc.py`: the exact Delayed-Acceptance Hutch++ Block-Lanczos SLQ + CG sampler.
- `harness.py`: the spatial GP targets, matvec accounting, reference sampler, gates, and scoring.
- `program.md`: the idea brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
