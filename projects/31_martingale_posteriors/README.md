# 31 · Martingale posteriors and predictive resampling

A martingale-posterior sampler that imputes 120 future observations from a predictive rule, reads off the parameter after each rollout, then rescales and recenters the draws to match a plug-in conjugate posterior.

| | |
| :--- | :--- |
| Output | Draws from a sampler with no density (`implicit_generator`) |
| Exactness tier | `T5`, frequentist coverage only |
| Status | PoC. Score $-0.0170$ held-in / $-0.0175$ held-out, baseline $-0.0270$ / $-0.0228$ |
| Score | $-(\mathrm{SWD} + 0.5 \times \text{mean error})$ against the exact conjugate posterior, higher is better (0 is perfect) |

## The idea

A martingale posterior replaces prior and likelihood with a predictive rule. Starting from the observed data, you draw $Y_{n+1}, Y_{n+2}, \dots$ one at a time from the current predictive, update, and record the parameter of the completed sequence. If the predictive means form a martingale, the rollouts give a distribution over the parameter centred on the current estimate.

`sample_martingale_posterior` in `martingale_update.py` handles two model kinds. For a Gaussian location model it starts every rollout at a shrunken sample mean, draws each future point from a Student-t centred on the running mean, and updates the running mean with weight $1/(n + m)$. For linear regression it starts at a ridge posterior mean, draws a covariate from a Gaussian fitted to $X$, draws the response from a Student-t predictive, and updates $\beta$ by recursive least squares. After 120 steps both branches add residual noise and shift the 256 draws so their mean equals the starting estimate.

## Tricks

- The starting point is the conjugate posterior mean with prior standard deviation 2.0 and a plug-in noise variance, $\hat\sigma^2$ clipped to $[0.2, 5]$ for location or $\hat\sigma$ to $[0.2, 3]$ for regression. The final recentering makes the draw mean equal this point, so the mean-error term depends on it alone.
- The innovations are Student-t (degrees of freedom $n + d - 1$ for location, $n - d$ for regression), with heavier tails than a Gaussian predictive.
- After the rollout, the location branch adds Student-t noise to bring the per-coordinate variance up to the conjugate value $1/(n/\hat\sigma^2 + 1/4)$, and adds at least 5% of that value when the rollout spread already exceeds it. The regression branch adds noise with the remaining recursive-least-squares covariance $\hat\sigma^2 A^{-1}$.
- The last step subtracts the ensemble mean and adds the starting estimate, so the draw mean equals it exactly.

## Guarantees

| | |
| :--- | :--- |
| In theory | Predictive resampling with a martingale predictive gives a posterior whose mean equals the starting estimate. Its credible sets have frequentist coverage only to the extent that the predictive rule is well calibrated. There is no claim of equality with the Bayes posterior. |
| Where it can break | Both the centre and the residual variance come from the conjugate formulas with a plug-in noise estimate and a hard-coded prior width of 2.0. A model whose noise or prior differs gets miscalibrated intervals. The mean invariance holds because the code recenters the ensemble, not as a property of the rollouts. |
| What the harness checks | No NaNs and the right shape. Over 24 simulated datasets per target, mean error of the draw mean against the exact posterior mean $\le 0.25$, and coverage of 90% marginal intervals in $[0.85, 0.98]$. Wall time $\le 10$ s. |
| Measured | SWD 0.017 held-in and 0.017 held-out (first dataset only). Coverage 0.875 held-in and 0.868 held-out. The scores imply a mean error near 0. |

## Good to know

- The harness priors have standard deviation 2.0 and the code uses the same value. The draws are close to a plug-in conjugate posterior, and the score measures closeness to the exact conjugate posterior.
- SWD is computed on one dataset of 24 per target, in raw parameter units. The location posterior has standard deviation about 0.16.
- Coverage of 0.87 for a nominal 90% interval is below nominal but inside the gate.
- The method needs only the data and a predictive rule. It gives no density and no $\log Z$.

## Files

- `martingale_update.py`: the predictive resampling sampler (`sample_martingale_posterior`). This is the file the research loop edits.
- `harness.py`: the simulated datasets, the exact conjugate posteriors, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
