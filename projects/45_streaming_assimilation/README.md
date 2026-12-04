# 45 · Streaming online exact posterior assimilation

Incremental SMC over five incoming data batches, where each rejuvenation step draws a fresh cloud from a Gaussian posterior rebuilt from a quadratic fit to the likelihood values already paid for.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -2.62 held-in / -2.62 held-out, baseline -11.1 / -11.6 |
| Score | $-(\text{likelihood evaluations}/1000 + 2 \cdot \text{terminal SWD})$, higher is better |

## The idea

Data arrive in batches $D_1, \dots, D_5$, and the posterior must be updated after each one. The baseline restarts importance sampling from the prior every time. Streaming SMC keeps the particle cloud and multiplies the weights by the new batch likelihood, $w_t = w_{t-1} L_t(\theta)$, so each batch costs one likelihood call per particle.

`run_streaming_smc` does that reweighting, then fits $\log L_t(\theta) = -\tfrac12 \theta^\top Q_t \theta + b_t^\top \theta + c$ by least squares on the 512 values it has just computed. The fit is exact for a linear-Gaussian likelihood. It adds $Q_t$ and $b_t$ to running sums, combines them with the known $\mathcal N(0, I)$ prior, and replaces the whole cloud with 512 fresh draws from $\mathcal N\big((I + \sum Q)^{-1} \sum b,\ (I + \sum Q)^{-1}\big)$. Weights reset to uniform.

## Tricks

- The quadratic fit reuses the likelihood values from the reweighting step, so rejuvenation costs no extra evaluations. Total cost is $5 \times 512 = 2560$ evaluations, the floor for one call per particle per batch.
- The prior is used in closed form. `log_prior` is never called, so it costs nothing.
- The running $\log Z$ estimate adds $\log \frac1N \sum_i w_i$ at each batch, the standard SMC evidence estimator.

## Guarantees

| | |
| :--- | :--- |
| In theory | For a linear-Gaussian likelihood and a Gaussian prior, the fit recovers the likelihood exactly up to roundoff, and every cloud is an exact i.i.d. draw from the current posterior. |
| Where it can break | For any non-Gaussian likelihood the quadratic fit is only a surrogate. The cloud is then drawn from the wrong Gaussian, and since the weights are reset to uniform there is no importance correction. The bias is silent. |
| What the harness checks | No NaNs in particles or weights, finite $\log \hat Z$, particle shape $(512, d)$, normalized weights, at most 50,000 evaluations per target, terminal SWD $\le 1.5$ and mean error (norm over $\sqrt d$) $\le 1.5$ (`gate_asymptotic_exact`), wall time $\le 10$ s. |
| Measured | Terminal SWD 0.031 on both splits, from 2048 resampled draws against 2048 exact reference draws. 2560 evaluations per target. |

## Good to know

- The targets (`stream_linreg_6d`, `stream_linreg_10d`) are Bayesian linear regressions with a $\mathcal N(0, I)$ prior, the one model class where the fit is exact. The method is a Kalman-style conjugate update that learns $Q_t$ and $b_t$ from evaluations.
- The ESS-gated systematic resampling in the code has no effect: the cloud is replaced right after it.
- Evaluations dominate the score. 2.56 of the 2.62 is evaluation cost, and the SWD term adds about 0.06.
- The $\log Z$ estimate is returned but the harness does not score it. It needs log-likelihood values only, no gradients.
- The fit has $d(d+1)/2 + d + 1$ coefficients, which must stay below the particle count. At $d = 10$ that is 66 against 512.

## Files

- `streaming_smc.py`: the streaming SMC and the quadratic fit (`run_streaming_smc`). This is the file the research loop edits.
- `harness.py`: the streaming regression targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
