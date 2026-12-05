# 62 · Fourier-domain posterior recovery

Approximate Bayesian computation (ABC) that compares simulated and observed data through their empirical characteristic functions (ECF), for location models whose noise has no usable closed-form density.

| | |
| :--- | :--- |
| Output | Posterior moments, no samples (`functional`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -0.042 held-in / -0.154 held-out, baseline -0.633 / -0.960 |
| Score | Minus the mean over targets of (mean error + variance error), each an L2 norm divided by $\sqrt{d}$. Higher is better, 0 is perfect |

## The idea

The targets are location models $y_i = \theta + \varepsilon_i$ with $\alpha$-stable, normal plus Laplace, or normal plus shifted exponential noise. The harness gives a prior sampler, a prior density, and a simulator, and it refuses every likelihood call. The noise characteristic function is simple even where the density is not, so the ECF $\hat\varphi(t) = n^{-1} \sum_j e^{i t y_j}$ at a few frequencies $t$ is a natural summary statistic. Heavy tails do not hurt it, because $\lvert e^{ity} \rvert = 1$.

`estimate_fourier_bayes` in `fourier_bayes.py` runs two rounds of nearest-neighbour ABC on standardized ECF features (real and imaginary parts at 6 frequencies). It pools both rounds with exact importance weights $\pi(\theta_d) / q_{\text{pool}}(\theta_d)$ to cancel the fitted round-2 proposal bias, adjusts accepted draws with a centered Beaumont local linear regression, and returns the weighted mean and variance per coordinate.

## Tricks

- `_make_freqs` scales the base frequency grid $\{0.25, 0.6, 1.0, 1.6, 2.4, 3.4\}$ by an outlier-resistant data scale, the observed IQR divided by 1.349 with a floor of 0.25. This puts the frequencies where the observed ECF carries information.
- Each coordinate is fitted on its own. All coordinates share the same simulated data sets, while each keeps the draws whose ECF of that coordinate is closest. This avoids the curse of dimension in the ABC distance, and it relies on the harness targets having independent coordinates and an independent prior.
- Round 1 draws `n1 = 8000` prior samples and keeps the `k1 = 300` closest per coordinate. Round 2 proposes `n2 = 8000` samples from a 75/25 mixture of a Gaussian fitted to the round-1 accepted draws (standard deviation inflated by 1.6, floor 0.15) and the prior.
- Pooling both rounds keeps the `k2 = 300` closest of 16,000 draws per coordinate. Each accepted draw gets a Gaussian ABC kernel weight (bandwidth equal to the median accepted distance) multiplied by the exact importance ratio $\pi(\theta_d) / q_{\text{pool}}(\theta_d)$, where $q_{\text{pool}}$ is the balance-heuristic mixture of the round-1 prior and the round-2 mixture proposal.
- A weighted ridge regression with an explicit intercept (centering the ECF feature residual $s - s_{\text{obs}}$ by its weighted mean) shifts each accepted draw to $s_{\text{obs}}$. The adjustment is dropped if any shifted value exceeds 10 in absolute value. The final variance divides by the finite-sample importance weight correction $1 - \sum w_i^2$ (floored at 0.5).

## Guarantees

| | |
| :--- | :--- |
| In theory | Importance-weighted ABC with a fixed summary converges to the posterior given that summary as the tolerance goes to 0 and the simulation count goes to infinity. The ECF at 6 frequencies is not sufficient, so even that limit carries summary bias. |
| Where it can break | Coordinates that are dependent in the posterior would be fitted as if independent. Extreme importance weight ratios can shrink effective sample size if the round-1 proposal misses the posterior support, and the local linear regression is still an approximation. |
| What the harness checks | No likelihood calls (they raise). At most 50,000 simulations per target. Finite output with the right shape, every variance $> 0$, and every value $\lvert x \rvert \le 10^6$ (the `T3` gate). Wall time $\le 10$ s. |
| Measured | Held-in score is -0.041848 and held-out score is -0.154098 (baseline -0.632638 and -0.960008). The run used 16,000 simulations per target and 0.76 s wall time. |

## Good to know

- The estimator is simulator-only for the likelihood. It uses the known Gaussian prior density $\pi(\theta_d) = \mathcal{N}(0, \text{prior\_std}^2)$ for importance reweighting and never evaluates a likelihood.
- The reference moments come from numerical Fourier inversion of the exact noise characteristic function on a 201-point grid over $[-4, 4]$, per coordinate.
- The `T3` gate checks finite values below $10^6$. The score is the measure of accuracy.
- The method returns marginal mean and variance per coordinate. It gives no samples, no covariance, and no $\log Z$.
- Every target has 12 or 14 observations in 2 or 3 dimensions with independent coordinates.

## Files

- `fourier_bayes.py`: the two-stage importance-weighted ECF-ABC estimator.
- `harness.py`: the simulator-only targets, reference moments, gates, and scoring.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
