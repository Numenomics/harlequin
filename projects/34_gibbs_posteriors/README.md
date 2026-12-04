# 34 · Auto-calibrated Gibbs posteriors

A generalized-Bayes sampler for misspecified linear regression: a Huber-loss Gibbs posterior whose learning rate $\eta$ is picked by holdout predictive likelihood, sampled with preconditioned MALA.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T5`, frequentist coverage only |
| Status | PoC. Score $-2.02$ held-in / $-1.80$ held-out, baseline $-2.03$ / $-1.81$ |
| Score | $-(\text{interval width} + \text{test NLL} + 5 \max(0, 0.88 - \text{coverage}))$, higher is better |

## The idea

When the noise model is wrong (Student-t noise or outliers fitted with a Gaussian likelihood), the Bayes posterior can be overconfident or pulled by outliers. A Gibbs posterior replaces the log-likelihood with a loss: $\pi_\eta(\theta) \propto \exp(-\eta \sum_i \ell(y_i - x_i^\top \theta))\, \pi(\theta)$. The loss sets what the posterior targets. The learning rate $\eta$ sets how wide it is, and nothing in the model fixes $\eta$, so it has to be calibrated.

`sample_gibbs_posterior` in `gibbs_calibrator.py` uses the Huber loss with threshold $\delta = 1.5\,\hat\sigma_{\mathrm{MAD}}$ from ridge residuals, clipped to $[0.8, 3]$ times the model scale. It picks $\eta$ from a grid by predictive NLL on a random 30% holdout, then runs two chains of preconditioned MALA (320 steps, 120 burn-in) on the Gibbs posterior with a $N(0, 4 I)$ prior.

## Tricks

- The MAP for each $\eta$ comes from iteratively reweighted least squares (IRLS) with Huber weights. The grid search warm-starts each fit from the previous one.
- One grid candidate is a sandwich temperature, $\eta = \mathrm{tr}(H^{-1}) / \mathrm{tr}(H^{-1} J H^{-1})$, with $H$ the Huber Hessian and $J$ the score covariance at the $\eta = 1$ MAP. It matches the Gibbs posterior width to the sandwich variance of the M-estimator. It is clipped to $[0.5, 6]$.
- The holdout NLL adds the parameter variance from the Laplace approximation to a MAD-based residual variance, so the grid search prices both fit and width. The selected $\eta$ is clipped to $[0.6, 5]$.
- The MALA preconditioner is the diagonal of the inverse Huber Hessian at the MAP, and the chains start near the MAP.

## Guarantees

| | |
| :--- | :--- |
| In theory | For a fixed $\eta$, MALA targets the Gibbs posterior exactly in the limit of long chains. The Gibbs posterior concentrates on the minimiser of the expected Huber loss. Its credible sets have correct asymptotic coverage only if $\eta H$ equals the inverse sandwich covariance, which a scalar $\eta$ achieves only when the two matrices are proportional. |
| Where it can break | The $\eta$ chosen by a single 70/30 split is noisy on 60 to 80 points. A scalar $\eta$ cannot fix a mismatch in the shape of the covariance. The Huber minimiser equals the true coefficient only when the noise is symmetric. |
| What the harness checks | No NaNs and at least two chains. Mean coverage of 90% marginal intervals for the true $\theta$ over 16 simulated datasets in $[0.85, 0.98]$. Wall time $\le 10$ s. |
| Measured | Coverage 0.875 held-in and 0.885 held-out. Mean interval width 0.502 and 0.432. Test NLL 1.489 and 1.364. |

## Good to know

- The gain over standard Bayes is small. Coverage rose from 0.859 to 0.875 held-in, which cut the coverage penalty from 0.105 to 0.025. Intervals got wider (0.426 to 0.502), and the NLL fell by 0.013.
- The harness NLL uses a Gaussian predictive with the noise variance fixed at 1, so the method can only move the NLL through the predictive mean and the parameter spread.
- 16 datasets with 4 or 6 coordinates give 64 or 96 coverage indicators per target. If they were independent, the coverage estimate would have a standard error of about 0.03 to 0.04.
- The sampler ignores the `n_steps`, `burn_in`, `step_size` and `eta` arguments and uses its own fixed values.
- The method needs the loss and its gradient. It gives no $\log Z$.

## Files

- `gibbs_calibrator.py`: the loss, the $\eta$ calibration and the MALA sampler (`sample_gibbs_posterior`). This is the file the research loop edits.
- `harness.py`: the misspecified regression datasets, the coverage gate and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
