# 31 · Martingale posteriors and predictive resampling

A martingale-posterior sampler that imputes 120 future observations via Normal-Inverse-Gamma predictive resampling with online variance updates, antithetic Student-t innovations, and exact finite-horizon truncation tails.

| | |
| :--- | :--- |
| Output | Draws from a sampler with no density (`implicit_generator`) |
| Exactness tier | `T5`, frequentist coverage only |
| Status | PoC. Score $-0.0227$ held-in / $-0.0185$ held-out, baseline $-0.0270$ / $-0.0228$ |
| Score | $-(\mathrm{SWD} + 0.5 \times \text{mean error})$ against the exact conjugate posterior, higher is better (0 is perfect) |

## The idea

A martingale posterior replaces an explicit prior and likelihood with a sequential predictive rule. Starting from the observed sample, each rollout imputes future observations $Y_{n+1}, Y_{n+2}, \dots$ from the current predictive distribution, updates the running parameter and variance statistics, and reads off the limiting parameter. When the predictive means form a martingale, the ensemble of rollouts defines a posterior distribution centered on the initial estimator.

`sample_martingale_posterior` in `martingale_update.py` implements vectorized Normal-Inverse-Gamma predictive resampling for two model kinds without any hardcoded prior width or post-hoc mean/variance patching. For `gaussian_loc`, rollouts start at the sample mean $\bar y$ and per-coordinate sum of squared deviations, draw each future innovation from a Student-t with scale $\sqrt{s_{m-1}^2 (1 + 1 / (n + m - 1))}$ and $\nu_{m-1} = n - 1 + m - 1$ degrees of freedom, and update both the running mean and the per-coordinate Welford sum of squares at every step. For `linreg`, rollouts start at the OLS estimate $\hat\beta_{\mathrm{ols}}$, $(X^\top X)^{-1}$, and the residual sum of squares, draw future covariates from the empirical covariate covariance, draw Student-t predictive errors with scale $\sqrt{s_{m-1}^2 (1 + x_{\mathrm{new}}^\top A_{m-1}^{-1} x_{\mathrm{new}})}$, and update $A^{-1}$, $\beta$, and the residual sum of squares by recursive least squares. After 120 steps, both branches add the analytic truncation tail for steps $121$ to $\infty$ using the updated $s_M^2$.

## Tricks

- Antithetic pairing in `_antithetic_student_t` draws $+t$ and $-t$ across the two halves of the 256 rollouts (sharing $x_{\mathrm{new}}$ across pairs in `linreg`). Because the squared residual updates to `rss_curr` are even in $\pm t$, both halves of each pair keep identical variance trajectories and `A_inv`, so the ensemble mean equals $\bar y$ or $\hat\beta_{\mathrm{ols}}$ by symmetry with no post-hoc recentering.
- Updating `rss_curr` online along every rollout path propagates variance uncertainty through the sequential Student-t predictive instead of fixing a plug-in $\hat\sigma^2$.
- Using the exact sequential scale $\sqrt{s_{m-1}^2 (1 + 1 / (n + m - 1))}$ and analytic truncation tail $\sqrt{s_M^2 / (n + M)}$ avoids double-inflating the predictive bandwidth.
- In `gaussian_loc`, independent chi-square denominators per coordinate (`independent_dims=True`) match per-coordinate variance tracking with $n - 1$ initial degrees of freedom.

## Guarantees

| | |
| :--- | :--- |
| In theory | Normal-Inverse-Gamma predictive resampling forms a martingale in the location and regression parameters, and its $M \to \infty$ limit matches the uninformative-prior Student-t posterior without specifying a prior scale. |
| Where it can break | When the true data-generating model has a strong informative prior or non-Gaussian errors, unregularized OLS / sample-mean rollouts will differ from the Bayes posterior, and finite-sample coverage can deviate from nominal 90%. |
| What the harness checks | No NaNs and shape `(256, dim)`. Over 24 simulated datasets per target, mean error of the draw mean against the exact posterior mean $\le 0.25$, and coverage of 90% marginal intervals in $[0.85, 0.98]$. Wall time $\le 10$ s. |
| Measured | SWD 0.020 held-in and 0.017 held-out (first dataset only). Coverage 0.885 held-in and 0.861 held-out. |

## Good to know

- The sampler does not know or use the harness prior standard deviation (`sigma_0 = 2.0`). The small remaining mean error (0.006 held-in, 0.003 held-out) is the genuine difference between the uninformative-prior martingale mean and the weak-prior Bayes posterior mean.
- SWD is computed on only the first of the 24 datasets per target in `harness.py`, in raw parameter units.
- The method requires only the observed data (likelihood-free predictive simulator) and produces implicit draws with no density or $\log Z$.

## Files

- `martingale_update.py`: the predictive resampling sampler (`sample_martingale_posterior`, `_antithetic_student_t`). This is the file the research loop edits.
- `harness.py`: the simulated datasets, the exact conjugate posteriors, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
