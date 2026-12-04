# 92 · Russian-roulette Lanczos pseudo-marginal MCMC

MCMC for Gaussian-process hyperparameters with a cost counted in kernel matrix-vector products (matvecs). The code is still the baseline: random-walk Metropolis-Hastings (RWMH) on the exact Cholesky log posterior.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 1.40 held-in / 0.476 held-out |
| Score | Mean minimum ESS per 1000 matvecs minus 0.5 × mean SWD, higher is better |

## The idea

The brief asks for pseudo-marginal MCMC. The GP log marginal likelihood needs $\log \det K(\theta)$ and $y^\top K(\theta)^{-1} y$. Stochastic Lanczos quadrature (SLQ) with Hutchinson probes and conjugate gradients (CG) estimate both from matvecs alone. A Russian-roulette truncation makes the likelihood estimate unbiased, and the sampler then targets the exact posterior. Correlated probes between the current and proposed state would cut the variance. None of that is built yet.

The baseline calls the exact `target.log_prob`, which factors $K(\theta)$ by Cholesky. The harness charges $n_{\text{obs}}$ matvecs for each call. Each chain is an isotropic RWMH started near the origin.

## Tricks

- During warmup the proposal scale follows $\sigma \leftarrow \sigma \, e^{0.05(a - 0.35)}$, with $a$ the 0 or 1 acceptance, which aims at 35% acceptance. It is clipped to $[10^{-3}, 3]$ and frozen after warmup.
- Nothing further is built. There is no SLQ, CG, roulette or probe correlation.

## Guarantees

| | |
| :--- | :--- |
| In theory | RWMH with a fixed scale on an exact log density leaves the posterior invariant. Draws are exact in the limit of long run time. A pseudo-marginal version keeps this only if its likelihood estimate is unbiased and almost surely positive. |
| Where it can break | The baseline has no approximation. With 250 draws per chain the error is Monte Carlo error. A future SLQ estimator would be biased in $\exp$ space unless it is debiased, and a Russian-roulette estimate can turn negative. |
| What the harness checks | No NaNs, draws within $\pm 10^6$. SWD $\le 1.0$ and mean error $\le 0.5$ per $\sqrt d$ against the reference. At most 250,000 matvecs per target, wall $\le 10$ s. |
| Measured | Held-in: 1.43 ESS per 1000 matvecs, mean SWD 0.053. Held-out: 0.50 ESS per 1000 matvecs, SWD 0.052. 4 chains of 250 draws. Wall 3.5 s. |

## Good to know

- The cost model is artificial. A Cholesky call costs $n_{\text{obs}}$ matvecs, 24 to 32 here. SLQ with several probes and several Lanczos steps per probe can use more matvecs than that at these sizes. The pseudo-marginal route may not pay off under this score.
- `matvec` builds the full kernel matrix on each call, so wall time does not follow the matvec count.
- The harness cannot check that a likelihood estimate is unbiased or positive. It checks only the draws.
- The posteriors are small: log length scale and log signal scale in 2D, plus log noise scale in the 3D held-out target, with a $N(0, 1.2^2)$ prior. The reference is 1500 draws resampled from 6000 prior draws by importance weight, so it carries its own error.
- `SpatialGPTarget._exact_log_post` is reachable from the sampler and charges no matvecs. Only the public methods are metered.

## Files

- `lanczos_pm_mcmc.py`: the sampler. This is the file the research loop edits.
- `harness.py`: the GP targets, matvec accounting, gates and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
