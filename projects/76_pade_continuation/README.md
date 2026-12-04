# 76 · Multipoint Borel-Padé analytic continuation

Estimates $\log Z$, posterior means and posterior variances at $\beta = 1$ from tempered statistics measured only at $\beta \le 0.35$, by fitting rational functions on a grid of small $\beta$ and evaluating them at $\beta = 1$. Borel resummation is not built.

| | |
| :--- | :--- |
| Output | Moments and $\log Z$ without samples (`functional`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score -0.067 held-in / -0.077 held-out, baseline -1.94 / -0.66 |
| Score | Minus the mean over targets of $\lvert \log Z \text{ error} \rvert$ + RMSE of the mean + RMSE of the variance, higher is better |

## The idea

At high temperature (small $\beta$ in $p_\beta \propto p_0 L^\beta$) the tempered posterior is close to the prior and cheap to estimate. Its moments and $E_\beta[\log L]$ are smooth in $\beta$, so a rational approximant fitted at small $\beta$ can continue to $\beta = 1$.

`estimate_pade_continuation` in `pade_continuation.py` queries the harness at 15 Chebyshev-Lobatto points on $[0, 0.35]$. Each query returns the tempered mean, variance and $E_\beta[\log L]$. The code maps $\beta$ to $w = \beta / (1 + \beta)$, fits $P(w)/Q(w)$ to each quantity by linearized least squares over all 15 points, and evaluates the fit at $w = 0.5$ ($\beta = 1$). Means and variances use degree [2/2], one fit per coordinate. For $\log Z$ it uses thermodynamic integration, $\log Z = \log Z_0 + \int_0^1 E_\beta[\log L]\, d\beta$: the trapezoid rule on the measured points over $[0, 0.35]$, and the [3/2] fit on 66 points over $[0.35, 1]$.

## Tricks

- Only the tail $[0.35, 1]$ of the $\log Z$ integral depends on the extrapolation. The part over $[0, 0.35]$ uses measured values.
- Each query asks the harness for 20,000 importance-sampling draws and is repeated 3 times with different seeds, so each grid point averages 60,000 draws. The harness default is 1,500.
- The fit is linearized: it solves $P(w) - y\,(Q(w) - 1) \approx y$ with $Q(0) = 1$ by `lstsq`, so one linear solve gives the coefficients. It is a least-squares rational fit over 15 points, not a Padé approximant matched to Taylor coefficients.
- Guards: if the fitted denominator at the evaluation point is below $10^{-3}$ or the value is huge, the code falls back to a 3-point [1/1] formula. The continued $E_\beta[\log L]$ is clipped to a band around the measured range. Variances are floored at $10^{-4}$, and an extrapolated variance far above the measured range is replaced by the largest measured value.

## Guarantees

| | |
| :--- | :--- |
| In theory | None at finite order. For the Gaussian targets each coordinate's mean and variance is a [1/1] rational function of $w$, so the [2/2] family contains the truth and the error comes from query noise and fit conditioning. $E_\beta[\log L]$ sums terms with denominators $(a + \beta \lambda_d)^2$ for different $\lambda_d$. Its denominator has degree $2D$, so the [3/2] fit only approximates it, even for Gaussians. |
| Where it can break | Non-rational $\beta$ dependence, a pole near the path, and noise in the high-temperature estimates. An over-parametrized least-squares fit can also produce a spurious pole and zero. The guards catch only extreme values. Errors are silent. |
| What the harness checks | Every query must have $0 \le \beta \le 0.35$, or it raises `PhaseViolationError`. Finite `log_Z`, `mean` and `var`, and wall time $\le 10$ s. There is no accuracy gate. |
| Measured | $\log Z$ error 0.032 held-in and 0.024 held-out. Total error (the three terms summed, averaged over targets) 0.067 held-in and 0.077 held-out. Wall time 0.80 s. |

## Good to know

- The harness computes the high-temperature statistics itself, by self-normalized importance sampling from the prior. The solver sees only those summaries, so it needs no access to $\log p$. The harness does not limit `n_samples`, so the solver buys lower noise by asking for more draws.
- The non-Gaussian targets are close to Gaussian. Their quartic penalty is $0.0125\, x^4$ (`skew_student_2d`) or $0.01\, x^4$ (`anharmonic_4d`) per coordinate, which is small against the Gaussian likelihood. `skew_student_2d` is not a Student-t. The good scores say little about targets far from Gaussian.
- The ground truth is closed form for the Gaussian targets and 41-point Gauss-Hermite quadrature for the quartic ones. All targets factorize over coordinates.
- The target object carries `true_log_z`, `true_mean` and `true_var`. The solver does not read them. It reads only `query_high_temp` and `log_z_prior`.
- $w = \beta / (1 + \beta)$ is a Möbius map. A rational function of $w$ is still rational in $\beta$, so the map changes the parametrization and the point spacing of the fit. It adds no non-rational freedom.

## Files

- `pade_continuation.py`: the continuation solver. This is the file the research loop edits.
- `harness.py`: the tempered targets, the $\beta$ gate, the exact values and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
