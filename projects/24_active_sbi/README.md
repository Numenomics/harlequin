# 24 · Active truncated simulation-based inference

A three-round sequential neural posterior estimation loop without a neural net: polynomial regression of $\theta$ on $x$, proposals that narrow round by round, and an ABC-style local regression adjustment at $x_{\text{obs}}$. The budget is 2000 simulator calls.

| | |
| :--- | :--- |
| Output | Posterior samples with an approximate $\log q$ (`tractable_density`) |
| Exactness tier | `T5`, frequentist coverage only |
| Status | PoC. Score -0.100 held-in / -0.324 held-out, baseline -0.118 / -0.425 |
| Score | $-(\text{SWD} + 0.5 \cdot \text{mean error})$ against an importance-sampled reference posterior, higher is better |

## The idea

In simulation-based inference the likelihood is unknown, and only simulations $x \sim p(x \mid \theta)$ are available. Neural posterior estimation fits $q(\theta \mid x)$ on simulated pairs. Truncated sequential NPE (TSNPE) spends later rounds on parameters near the current posterior at $x_{\text{obs}}$ instead of the whole prior.

`fit_tsnpe` in `sbi_loop.py` replaces the network with a conditional Gaussian: $\theta \approx W^\top \phi(x) + \varepsilon$ with degree-2 polynomial features $\phi$, fitted by ridge regression. Round 1 draws 700 parameters from the prior. Rounds 2 and 3 (650 each) draw from the current Gaussian estimate at $x_{\text{obs}}$, truncated to a whitened radius of 3.0 and then 2.4. Each round refits with Gaussian kernel weights on $\lVert x - x_{\text{obs}} \rVert$, with a bandwidth at the 45th and then 30th percentile of the distances.

## Tricks

- The final draws use ABC-style regression adjustment: every simulated $\theta_i$ is shifted by $\hat\mu(x_{\text{obs}}) - \hat\mu(x_i)$ and resampled with its kernel weight. A small Gaussian jitter (5% of the local scale) breaks ties between repeated atoms.
- 45% of the output comes from a two-component Gaussian mixture instead. The residuals are split at the weighted median along their first principal axis, and each half gets its own mean and covariance. This gives some shape when the posterior is curved.
- The proposal covariance blends the regression residual covariance with the kernel-weighted residual covariance at $x_{\text{obs}}$, half and half.
- The round 1 fit is kept as a separate amortized estimator. The harness uses it for the coverage check.

## Guarantees

| | |
| :--- | :--- |
| In theory | None for the reported samples. The `T5` claim is calibrated coverage, and the harness measures it on the round 1 estimator only. |
| Where it can break | Rounds 2 and 3 draw $\theta$ from a Gaussian proposal, not from the prior. The kernel-weighted fit and the adjustment do not correct for that, so the result estimates the posterior under the proposal instead of the prior. With a wide prior (standard deviation 1.5) the effect is small, but it does not vanish. A conditional Gaussian or a two-component mixture cannot represent a multimodal posterior. |
| What the harness checks | 90% coverage in $[0.80, 0.99]$ (120 calibration draws from the prior, one random projection each), at most 2000 simulator calls, no NaN in samples or $\log q$, wall time $\le 15$ s. |
| Measured | SWD 0.092 held-in and 0.289 held-out. Coverage 0.887 held-in and 0.917 held-out. |

## Good to know

- The coverage gate tests `global_estimator`, the round 1 polynomial Gaussian fitted on prior draws. It says nothing about the posterior samples that are scored.
- The returned $\log q$ is the density of a three-part Gaussian mixture. It is not the density of the returned samples, 55% of which are regression-adjusted resamples. Its component weights sum to 1.25, so it is not normalized either. The harness only checks that $\log q$ is finite.
- Held-in SWD did not improve (0.089 to 0.092). The held-in gain comes from the mean error. The main gain is held-out, on `two_moons_sbi_2d`.
- All three simulators are 2-dimensional with Gaussian noise. The "active" part is the narrowing proposal. No acquisition function (such as BALD) is in the code.
- The whole run takes about 0.3 s. It needs only the simulator and prior draws.

## Files

- `sbi_loop.py`: the sequential loop and the posterior construction. This is the file the research loop edits.
- `harness.py`: the three simulators, the reference posteriors, the simulator budget, the coverage check and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
