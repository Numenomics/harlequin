# 76 · Multipoint Borel-Padé analytic continuation

Estimates $\log Z$, posterior means and posterior variances at $\beta = 1$ from tempered statistics measured only at $\beta \le 0.35$, by fitting rational functions in $\beta$ and continuing them. The code so far is a three-point Padé-[1/1] baseline. Borel resummation is not built.

| | |
| :--- | :--- |
| Output | Moments and $\log Z$ without samples (`functional`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | Baseline only. Score -1.94 held-in / -0.66 held-out |
| Score | Minus the mean over targets of $\lvert \log Z \text{ error} \rvert$ + RMSE of the mean + RMSE of the variance, higher is better |

## The idea

At high temperature (small $\beta$ in $p_\beta \propto p_0 L^\beta$) the tempered posterior is close to the prior and cheap to estimate. Thermodynamic quantities such as $E_\beta[\log L]$ and the posterior moments are smooth in $\beta$, so a rational approximant fitted at small $\beta$ may continue to $\beta = 1$ past the range where a Taylor series diverges. `program.md` proposes Borel-Padé resummation, higher-order Padé on cumulants, and conformal maps of the $\beta$-plane.

`estimate_pade_continuation` in `pade_continuation.py` queries the harness at $\beta \in \{0.05, 0.20, 0.35\}$. Each query returns the tempered mean, variance and $E_\beta[\log L]$. The code takes finite-difference first and second derivatives at $\beta = 0.20$, fits $y(\beta) \approx (a_0 + a_1 \Delta) / (1 + c_1 \Delta)$ with $\Delta = \beta - 0.20$, and evaluates it per coordinate at $\beta = 1$. For $\log Z$ it continues $E_\beta[\log L]$ on a 41-point grid and integrates it over $[0, 1]$ with the trapezoid rule (thermodynamic integration).

## Tricks

- Thermodynamic integration turns $\log Z$ into the integral of one smooth scalar curve, which the same [1/1] fit continues.
- A pole guard: if $\lvert 1 + c_1 \Delta \rvert \le 0.15$ at the evaluation point, the code drops $c_1$ and falls back to linear extrapolation. The guard checks each evaluation point on its own, so the continued curve can switch between the two forms along the grid.
- The variance is floored at $10^{-4}$.
- Nothing beyond the three-point [1/1] fit is built.

## Guarantees

| | |
| :--- | :--- |
| In theory | None at finite order. A Padé approximant converges to the function when the function is well approximated by rationals on the continuation path. For the conjugate Gaussian targets each coordinate's mean and variance are exactly rational of degree [1/1] or lower in $\beta$, so the [1/1] form is right and the error comes from finite differences and query noise. |
| Where it can break | Non-rational $\beta$ dependence (the quartic targets), a pole near the path, and noise in the high-temperature estimates, which the second finite difference amplifies by $1/h^2$ with $h = 0.15$. The error is silent. |
| What the harness checks | Every query must have $\beta \le 0.35$, or it raises `PhaseViolationError`. Finite `log_Z`, `mean` and `var`, and wall time $\le 10$ s. There is no accuracy gate. |
| Measured | $\log Z$ error 0.392 held-in and 0.183 held-out. Total error (the three terms summed, averaged over targets) 1.94 held-in and 0.660 held-out. Wall time 0.01 s. |

## Good to know

- The harness computes the high-temperature statistics itself, by self-normalized importance sampling with 1,500 prior draws per query. The solver sees only those summaries, so it needs no access to $\log p$.
- The ground truth is closed form for the Gaussian targets and 41-point Gauss-Hermite quadrature for the quartic ones. All targets factorize over coordinates.
- `skew_student_2d` is a Gaussian likelihood with a quartic penalty. It is not a Student-t.
- The target object handed to the solver also carries `true_log_z`, `true_mean` and `true_var`. The harness does not stop a solver from reading them.
- The method gives $\log Z$ directly. It has no built-in failure signal.

## Files

- `pade_continuation.py`: the continuation solver. This is the file the research loop edits.
- `harness.py`: the tempered targets, the $\beta$ gate, the exact values and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
