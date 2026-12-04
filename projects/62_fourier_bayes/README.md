# 62 · Fourier-domain posterior recovery

Approximate Bayesian computation (ABC) that compares simulated and observed data through their empirical characteristic functions (ECF), for location models whose noise has no usable closed-form density.

| | |
| :--- | :--- |
| Output | Posterior moments, no samples (`functional`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -0.042 held-in / -0.177 held-out, baseline -0.63 / -0.96 |
| Score | Minus the mean over targets of (mean error + variance error), each an L2 norm divided by $\sqrt{d}$. Higher is better, 0 is perfect |

## The idea

The targets are location models $y_i = \theta + \varepsilon_i$ with $\alpha$-stable, normal plus Laplace, or normal plus shifted exponential noise. The harness gives a prior sampler and a simulator and refuses every likelihood call. The noise characteristic function is simple even where the density is not, so the ECF $\hat\varphi(t) = n^{-1} \sum_j e^{i t y_j}$ at a few frequencies $t$ is a natural summary statistic. Heavy tails do not hurt it, because $\lvert e^{ity} \rvert = 1$.

`estimate_fourier_bayes` in `fourier_bayes.py` runs two rounds of nearest-neighbour ABC on standardized ECF features (real and imaginary parts at 6 frequencies). It then corrects the accepted draws with a Beaumont-style local linear regression and returns the weighted mean and variance per coordinate.

## Tricks

- The frequency grid is scaled by the observed data. Frequencies $\{0.25, \dots, 3.4\}$ are divided by an outlier-resistant scale, the IQR over 1.349 with a floor of 0.25. This puts them where the observed ECF carries information for that data set.
- Each coordinate is fitted on its own. All coordinates share the same simulated data sets, but each keeps the draws whose ECF of that coordinate is closest. This avoids the curse of dimension in the ABC distance, and it is valid only because every harness target has independent coordinates and an independent prior.
- Round 2 proposes from a 75/25 mixture of a Gaussian fitted to the round-1 accepted draws (standard deviation inflated by 1.6) and the prior. Then it pools both rounds and keeps the 180 closest of 16,000 draws per coordinate.
- Accepted draws get Gaussian kernel weights with the median distance as bandwidth. A ridge regression of $\theta$ on the feature residual $s - s_{\text{obs}}$ moves each draw to $s_{\text{obs}}$. The adjustment is dropped if any adjusted value is above 10 in absolute value.
- The final variance is 0.75 times the weighted variance plus 0.25 times the unweighted variance, as a hedge against an over-tight estimate.

## Guarantees

| | |
| :--- | :--- |
| In theory | ABC with a fixed summary converges to the posterior given that summary as the tolerance goes to 0 and the number of simulations goes to infinity. The ECF at finitely many frequencies is not sufficient, so even that limit carries some bias. |
| Where it can break | Round-2 draws come from the fitted mixture, and the code does not reweight them by prior over proposal. The pooled acceptance step therefore targets proposal times ABC likelihood. The variance blend and the regression adjustment are heuristics. Coordinates that are dependent in the posterior would be fitted as if independent. |
| What the harness checks | No likelihood calls (they raise). At most 50,000 simulations per target. Finite output with the right shape, every variance $> 0$, and every value $\lvert x \rvert \le 10^6$ (the `T3` gate). Wall time $\le 10$ s. |
| Measured | The log records only the score. Mean plus variance error averages 0.042 held-in and 0.177 held-out. The run used 16,000 simulations per target and 0.96 s in total. |

## Good to know

- It needs a prior sampler and a simulator. It never evaluates a density.
- The reference moments come from numerical Fourier inversion of the exact noise characteristic function on a 201-point grid over $[-4, 4]$, per coordinate.
- The `T3` gate only checks for finite values below $10^6$. The score is the only measure of accuracy.
- The method returns two moments per coordinate. It gives no samples, no covariance and no $\log Z$.
- Every target has 12 or 14 observations in 2 or 3 dimensions. Nothing here tests correlated parameters.

## Files

- `fourier_bayes.py`: the ECF-ABC estimator. This is the file the research loop edits.
- `harness.py`: the simulator-only targets, the reference moments, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
