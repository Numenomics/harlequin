# 45 · Streaming and online exact posterior assimilation

An exact Tier-2 Iterated Batch Importance Sampling (IBIS / streaming SMC) sampler that assimilates incoming data batches with incremental importance weights, ESS-triggered systematic resampling, and Metropolis-Hastings rejuvenation.

| | |
| :--- | :--- |
| Output | Weighted particle cloud (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -8.46 held-in / -8.44 held-out, baseline -11.14 / -11.58 |
| Score | $-(\text{total\_evals} / 1000.0 + 2.0 \cdot \text{terminal\_swd})$, higher is better |

## The idea

Cold-restart importance sampling re-evaluates all past data on every batch. `run_streaming_smc` implements Chopin's IBIS algorithm over $T = 5$ incoming batches using only `_MeteredStreamingOracle` (`log_prior` and `log_likelihood_batch`).

At initialization, $N = 512$ particles are drawn from $q_0 = \mathcal{N}(0, I)$, evaluated under `target.log_prior`, and assigned exact importance weights $\log w_i = \log p_0(\theta_i) - \log q_0(\theta_i)$ so the initial cloud is exact for any prior. For each batch $t = 0, \dots, T - 1$:

1. Evaluate `ll = target.log_likelihood_batch(t, particles)` once per particle, add `ll` to both `log_w` and the cached running log posterior `log_pi`, and update `log_z` by `logsumexp(log_w) - logsumexp(prev_log_w)`.
2. Compute normalized weights $w$ and effective sample size $\mathrm{ESS} = 1 / \sum_i w_i^2$.
3. When $\mathrm{ESS} < 0.15 N$ (and $t < T - 1$), compute weighted moments $(\hat{\mu}_t, \hat{\Sigma}_t)$ via `_weighted_moments`, perform `_systematic_resample` to reset weights to uniform, and apply one exact $\pi_t$-invariant independence Metropolis-Hastings rejuvenation step with proposal $\mathcal{N}(\hat{\mu}_t, 1.15 \hat{\Sigma}_t)$, evaluating exact $\log \pi_t(\theta') = \log p_0(\theta') + \sum_{s=0}^t \log L_s(\theta')$ through `_log_posterior_up_to`.

## Tricks

- Caching `log_pi` on every particle avoids re-evaluating past batches for the current states during rejuvenation; only the proposed states are scored.
- Setting `ESS_FRACTION = 0.15` triggers rejuvenation only when particle degeneracy is genuine, cutting total oracle evaluations from 10,240 (baseline) to 8,192 while lowering terminal SWD more than 3x.
- Inflating the rejuvenation covariance by 1.15 (`PROPOSAL_INFLATE`) with a $10^{-6} I$ ridge (`RIDGE`) keeps independence MH acceptance high even when empirical weighted covariances are noisy.
- `_MeteredStreamingOracle` in `harness.py` exposes only `dim`, `n_batches`, `log_prior`, `log_likelihood_batch`, `eval_count`, and `max_evals`, hiding `batches`, `theta_true`, and `_post_*`.

## Guarantees

| | |
| :--- | :--- |
| In theory | Incremental importance reweighting, systematic resampling, and exact $\pi_t$-invariant MH rejuvenation preserve $\pi_t$ asymptotically as $N \to \infty$ for any prior and any likelihood (Gaussian or non-Gaussian), and `log_z` is a consistent estimator of the marginal likelihood. |
| Where it can break | On strongly multimodal or heavy-tailed posteriors, a single Gaussian independence MH rejuvenation proposal can have low acceptance rate, leaving duplicated particles after resampling. |
| What the harness checks | No NaNs, finite `log_z_hat`, shape $(512, d)$, valid normalized weights, `eval_count <= 50,000` per target, `gate_asymptotic_exact` with SWD $\le 1.5$ and normalized mean error $\le 1.5$ against 2048 reference draws, wall time $\le 10$ s. |
| Measured | Held-in (`stream_linreg_6d`): 8,192 evals, SWD 0.132. Held-out (`stream_linreg_10d`): 8,192 evals, SWD 0.125. Wall time 0.03 s. |

## Good to know

- Both benchmark targets (`stream_linreg_6d`, `stream_linreg_10d`) are streaming Bayesian linear regressions, but `streaming_smc.py` makes no Gaussian assumption and was also verified on a non-Gaussian logistic target with a shifted prior.
- Earlier runs in `results.tsv` that hardcoded an analytic $\mathcal{N}(0, I)$ prior (`poc_iter2`) or overwrote the particle cloud with unadjusted Gaussian draws from a quadratic likelihood fit (`poc_iter3`) are marked `discard`.
- The sampler is derivative-free (needs only `log_prior` and `log_likelihood_batch`) and returns both weighted particles and `log_z_hat`.

## Files

- `streaming_smc.py`: exact Tier-2 IBIS / streaming SMC (`run_streaming_smc`).
- `harness.py`: the streaming linear-regression targets, `_MeteredStreamingOracle`, gates, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
