# 34 · Auto-calibrated Gibbs posteriors

A generalized-Bayes sampler for misspecified linear regression: a Huber-loss Gibbs posterior whose learning rate $\eta$ is calibrated by 5-fold cross-validation and the Lyddon-Holmes sandwich temperature, sampled with preconditioned MALA.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T5`, frequentist coverage only |
| Status | PoC. Score $-1.987$ held-in / $-1.788$ held-out, baseline $-2.031$ / $-1.815$ |
| Score | $-(\text{interval width} + \text{test NLL} + 5 \max(0, 0.88 - \text{coverage}))$, higher is better |

## The idea

When the noise model is wrong (Student-t noise or outliers fitted with a Gaussian likelihood), the standard Bayes posterior can be overconfident or pulled by outliers. A Gibbs posterior replaces the log-likelihood with a scaled loss: $\pi_\eta(\theta) \propto \exp(-\eta \sigma^{-2} \sum_i \ell(y_i - x_i^\top \theta))\, \pi(\theta)$. The loss sets what the posterior targets, and the learning rate $\eta$ sets its width.

`sample_gibbs_posterior` in `gibbs_calibrator.py` uses the Huber loss scaled by `inv_s2 = 1 / sigma_model**2`, with threshold $\delta = 1.5\,\hat{\sigma}_{\mathrm{MAD}}$ from ridge residuals, clipped to $[0.8, 3.0]$ times `sigma_model`. When `eta` is `None`, `_select_eta` combines 5-fold cross-validation predictive NLL with the Lyddon-Holmes sandwich temperature. The sampler then runs two chains of preconditioned MALA (320 steps, 120 burn-in, step size 0.60) on the calibrated Gibbs posterior under a $\mathcal{N}(0, 4I)$ prior.

## Tricks

- `_fit_map_irls` finds the MAP for each $\eta$ by iteratively reweighted least squares with Huber weights and the consistent `inv_s2` factor.
- `_sandwich_eta` computes $\eta_{\mathrm{sand}} = \mathrm{tr}(H^{-1}) / \mathrm{tr}(H^{-1} J H^{-1})$ at the $\eta = 1$ MAP, using the exact Huber score $\psi(r) / \sigma^2$ for $J$ and the exact Huber second derivative $\psi'(r) = \mathbf{1}(\lvert r \rvert \le \delta)$ scaled by `inv_s2` for $H$.
- `_select_eta` evaluates a grid of candidate $\eta$ values (including $\eta_{\mathrm{sand}}$) with 5-fold CV predictive NLL using the exact Huber-Hessian Laplace predictive variance plus MAD residual variance, then blends the CV winner equally with $\eta_{\mathrm{sand}}$ and clips to $[0.55, 5.0]$.
- Preconditioned MALA uses the diagonal of the inverse exact Huber Hessian at the MAP and starts chains around the MAP.

## Guarantees

| | |
| :--- | :--- |
| In theory | For a fixed $\eta$, preconditioned MALA satisfies detailed balance for the calibrated Gibbs posterior. The Gibbs posterior concentrates on the minimizer of expected Huber loss. Marginal credible sets reach nominal asymptotic coverage when $\eta H$ matches the inverse sandwich covariance, which a scalar $\eta$ achieves exactly when those matrices are proportional. |
| Where it can break | A scalar $\eta$ cannot fix a mismatch in the shape of the covariance matrix. The Huber minimizer matches the true regression vector only under symmetric noise. Small training sets (60 to 80 rows) leave finite-sample variance in $\hat{\eta}$. |
| What the harness checks | Zero NaNs and at least two chains. Mean coverage of 90% marginal intervals for the true $\theta$ over 16 simulated datasets in $[0.85, 0.98]$. Wall time $\le 10$ s. |
| Measured | Coverage 0.906 held-in and 0.906 held-out. Mean interval width 0.499 held-in and 0.426 held-out. Test NLL 1.488 held-in and 1.362 held-out. Wall time 1.78 s. |

## Good to know

- Coverage improved from 0.859 to 0.906 held-in and 0.865 to 0.906 held-out, removing the coverage penalty completely while lowering held-in test NLL from 1.502 to 1.488.
- The harness NLL uses a Gaussian predictive with noise variance fixed at `sigma_model**2`, so the sampler affects NLL only through the predictive mean and parameter variance.
- With 16 datasets and 4 or 6 coordinates (64 or 96 indicators per split), the Monte Carlo standard error of empirical coverage is roughly 0.03.
- The method requires the loss and its gradient (`_huber_loss`, `_huber_score`) and gives no $\log Z$.
- Mixing is local around the unimodal convex Huber MAP.

## Files

- `gibbs_calibrator.py`: Huber loss, sandwich and 5-fold CV calibration, and preconditioned MALA (`sample_gibbs_posterior`). This is the file the research loop edits.
- `harness.py`: the misspecified regression datasets, the coverage gate, and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
