# 111 · Marginalizing Person-Level Wiener Drift Analytically in Hierarchical Latent-Trait Regression

Exact Gaussian marginalization of the person-level drift in hierarchical drift-diffusion (DDM) regression: Girsanov splits each trial's Wiener likelihood into a drift-independent zero-drift series (cached once per trial) plus a quadratic drift tilt, so the drift integral is closed form and the conditional drift is restored exactly as $\mathcal N(h/Q, 1/Q)$.

| | |
| :--- | :--- |
| Output | Exact per-person marginal factor & conditional drift reconstructor (`functional`) |
| Exactness tier | `T0`, finite-sample unbiased for the analytic drift integral (outer integration inherits its tier) |
| Status | PoC. Score -0.0128 held-in / -0.0175 held-out, baseline -0.0346 / -0.0553 |
| Score | $-\text{max\_err}/\text{tol} - 0.01\log_{10}(1+\text{Wiener series calls})$. Higher is better |

## The idea

For a DDM with boundary $a$, bias $w=1/2$, non-decision time $t_0$ and drift $d$, the first-passage log density of trial $j$ is

$$
\log f(T_j,\text{dec}_j; d,a) = \log f_0(T_j; a) + A_j d - \tfrac12 T_j d^2,
\qquad A_j = \tfrac{a}{2}(2\,\text{dec}_j-1),\quad T_j = rt_j - t_0,
$$

where $f_0$ is the *zero-drift* first-passage series. By Girsanov's theorem the drift only tilts the density by $\exp(d\cdot(\text{boundary}-z) - d^2T/2)$, and at $w=1/2$ the two boundary tilts are $\pm a/2$, so $f_0$ is independent of both drift and response sign. Summing over trials gives person-level sufficient statistics $T=\sum_j T_j$ and $A=\sum_j A_j$.

With additive drift $d=\alpha_1+u$, $u\sim\mathcal N(0,\tau_1^2)$, and Gaussian trait regression $y\sim\mathcal N(\beta_0+\beta_1u+\beta_2u_2+\beta_3u_3,\sigma^2)$, the integrand over $u$ is $\exp(hu-Qu^2/2)$ with

$$
Q=\tau_1^{-2}+T+\frac{\beta_1^2}{\sigma^2},\qquad h=A-T\alpha_1+\frac{\beta_1 e_i}{\sigma^2},\qquad e_i=y_i-\beta_0-\beta_2u_{i2}-\beta_3u_{i3}.
$$

Hence the integral is exact, $\int f_i(u)\,du = f_i(0)\sqrt{2\pi/Q}\,e^{h^2/(2Q)}$, and the conditional drift is exactly restored as $u\mid\text{data}\sim\mathcal N(h/Q,1/Q)$, preserving conditional independence across persons and keeping $\beta$ global. For exponential drift $d=e^{\alpha_1+u}$ the drift enters nonlinearly, but $f_0$ stays cached, so the remaining 1D integral over $u$ costs no extra Wiener series evaluations.

## Guarantees

| | |
| :--- | :--- |
| In theory | The drift split is exact for linear drift and fixed bias $w=1/2$; the $u$ integral and its conditional moments are closed-form Gaussian identities. The zero-drift series is cached once per trial and reused across every drift value, $\beta_1$ grid point and quadrature node. |
| Where it can break | The collapse is Gaussian only for additive drift (exponential drift needs 1D quadrature); $w=1/2$ is required unless a known-bias tilt is supplied; $t_0$ must stay below every RT (support wall); the outer $u_2,u_3$ integral is not implemented here, so its tolerance is inherited from whatever outer scheme is used. |
| What the harness checks | Zero-drift parity against an independent reflection series (`<= 1e-7`); drift tilt reproduces the analytic absorption probability and normalises (`<= 1e-5`); exact additive collapse vs dense 1D quadrature (`<= 1e-9`); conditional restoration mean/variance (`<= 1e-8`); exponential-drift cached-$f_0$ quadrature vs a fine reference (`<= 1e-6`); hierarchical $\beta_1$ posterior vs a direct-quadrature baseline (`max |\Delta\log p| <= 5e-3`, 95% width within $5\times10^{-2}$); PoC series calls $\le 6000$, wall time $\le 240$ s, zero NaNs. |
| Measured | PoC row (Colab CPU): held-in score -0.0128, held-out score -0.0175, 18 + 55 Wiener series calls, $\beta_1$ check 2.93 s, total wall 89.47 s. Baseline row (direct quadrature recomputing the series at every node, Colab CPU): held-in -0.0346, held-out -0.0553, 2,898 + 340,055 calls, $\beta_1$ check 19.18 s, total wall 87.75 s. Same accuracy (all errors $\le 4\times10^{-13}$), $\approx 4{,}700\times$ fewer series calls; the $\beta_1$ check is $6.5\times$ faster. End-to-end harness wall is dominated by building the fine quadrature reference, so it barely moves. |

## Scope of this PoC

- **Fixed bias only**: $w=1/2$ is enforced; the known-bias Girsanov tilt is listed in `MODEL_VARIANTS` but not implemented.
- **Conditional outer traits**: $u_2,u_3$ are treated as known covariates. The issue's "cut each person's 3D integral to a 2D feasible integral" is the intended next step; this PoC verifies the exact 1D drift collapse and restoration in isolation.
- **No CmdStan parity**: CmdStan is not available in this environment. Ground truth is instead an independent reflection-series representation, dense 1D quadrature, and the analytic absorption probability.
- **No HMC/NUTS benchmark**: the only baseline is direct quadrature. Wall-aware joint HMC and CmdStan NUTS are not compared.
- **Stage 2 not attempted**: leak/urgency/collapsing-bound generalized diffusions and the Girsanov–Poisson path estimator are out of scope.
- **CPU only**: all runs use JAX on CPU.

## Files

- `wiener_drift_collapse.py`: zero-drift series (cached), drift tilt, exact Gaussian collapse/restoration, exponential-drift quadrature, $\beta_1$ profile posterior, and the DDM-variant table. Mutable.
- `harness.py`: independent reflection-series and quadrature ground truth, analytic absorption check, collapse/restoration/$\beta_1$ checks, baseline mode, and score. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
