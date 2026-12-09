# 111 · Marginalizing Person-Level Wiener Drift Analytically in Hierarchical Latent-Trait Regression

Exact Gaussian marginalization of the person-level drift in hierarchical drift-diffusion (DDM) regression: Girsanov splits each trial's Wiener likelihood into a drift-independent zero-drift series (cached once per trial) plus a quadratic drift tilt, so the drift integral is closed form and the conditional drift is restored exactly as $\mathcal N(h/Q, 1/Q)$.

| | |
| :--- | :--- |
| Output | Exact per-person marginal factor & conditional drift reconstructor (`functional`) |
| Exactness tier | `T0`, finite-sample unbiased for the analytic drift integral (outer integration inherits its tier) |
| Status | PoC. Score -0.0128 held-in / -0.0177 held-out, baseline -0.0346 / -0.0553; all gates pass |
| Score | $-\max_c(\text{err}_c/\text{tol}_c) - 0.01\log_{10}(1+\text{measured Wiener series calls})$. Higher is better |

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
| What the harness checks | Zero-drift parity of both method branches against independent method-of-images *and* eigenfunction series (`<= 1e-7`); the drifted trial density (method and harness reference) against the closed-form Laplace transform $E[e^{-s\tau};\text{boundary}] = e^{\pm va/2}/(2\cosh(a\sqrt{v^2+2s}/2))$, which comes from the backward ODE and not from Girsanov, for $a\in\{1,1.7\}$, five drifts, $s\in\{0,0.5,2,8\}$ and both boundaries (`<= 1e-6`); exact additive collapse vs brute-force quadrature over $u$ of the product of per-trial densities, with no sufficient statistics or $h/Q$ algebra (`<= 1e-9`); conditional restoration mean/variance from the same quadrature (`<= 1e-8`); exponential-drift cached-$f_0$ quadrature vs a fine per-trial reference (`<= 1e-6`); hierarchical $\beta_1$ posterior vs direct 401-node quadrature (`max |\Delta\log p| <= 5e-3`, 95% width within $5\times10^{-2}$); PoC series calls $\le 6000$, wall time $\le 240$ s (a NaN fails every tolerance comparison). |
| Measured | Colab CPU, after the fixes. Shared checks: $f_0$ parity $8.0\times10^{-14}$; Laplace-transform error $2.2\times10^{-16}$. PoC row: collapse error $3.6\times10^{-15}$, restoration $5.6\times10^{-17}$, exponential drift $2.1\times10^{-13}$, $\beta_1$ curve $1.2\times10^{-6}$ (posterior mean 0.446, 95% width 1.436 in both); measured series calls 18 held-in and 5 + 50 held-out; $\beta_1$ check 3.32 s; total wall 38.7 s. Baseline row (direct quadrature recomputing the series at every node): errors $\le 1.9\times10^{-14}$ ($\beta_1$ $1.4\times10^{-8}$), measured calls 2,898 held-in and 10,005 + 330,050 held-out, $\beta_1$ check 22.5 s, total wall 54.8 s. At equal accuracy the collapse needs about $6{,}000\times$ fewer series calls, and the $\beta_1$ check runs $6.8\times$ faster. The measured counts equal the earlier hard-coded ones. |

## Scope of this PoC

- **Fixed bias only**: $w=1/2$ is enforced; the known-bias tilt is not implemented (see the variant table below).
- **Conditional outer traits**: $u_2,u_3$ are treated as known covariates. The issue's "cut each person's 3D integral to a 2D feasible integral" is the intended next step; this PoC verifies the exact 1D drift collapse and restoration in isolation.
- **No CmdStan parity**: CmdStan is not available in this environment. Ground truth is instead two independent series representations of $f_0$, the closed-form Laplace transform of the drifted exit time, and brute-force quadrature over $u$.
- **$\beta_1$ is a profile**: $\beta_0,\beta_2,\beta_3,\alpha_1,\tau_1,\sigma$ are held at their true values; the $\beta_1$ posterior is on a 41-point grid.
- **No HMC/NUTS benchmark**: the only baseline is direct quadrature. Wall-aware joint HMC and CmdStan NUTS are not compared.
- **Stage 2 not attempted**: leak/urgency/collapsing-bound generalized diffusions and the Girsanov–Poisson path estimator are out of scope.
- **CPU only**: all runs use JAX on CPU.

## DDM variants

| Variant | Drift | Bias | Status |
| :--- | :--- | :--- | :--- |
| Additive Gaussian drift | $\alpha_1+u$ | $w=1/2$ | Exact collapse, implemented |
| Exponential drift | $e^{\alpha_1+u}$ | $w=1/2$ | Cached $f_0$ + 1D quadrature, implemented |
| Known bias | $\alpha_1+u$ | known $w\ne1/2$ | Still Gaussian (tilts $v(a-z)$ and $-vz$), but $f_0$ then depends on the response; not implemented |
| Leak / urgency / collapsing bounds | $\mu(x,t)$ | two-barrier | Stage 2 (Girsanov–Poisson path estimator); not attempted |

## Fixes after review

- The ground truth reused the method's decomposition: the collapse and restoration references integrated $\log f_0 + Ad - Td^2/2$ built from the summed statistics, and the "absorption" check tested the harness's own copy of the same formula, never the method's density. Half of the $f_0$ parity range compared the method's reflection series with the same reflection series. Now the drifted density is checked against a Laplace transform derived without Girsanov, $f_0$ is compared with the *other* series representation as well, and the collapse reference is brute-force quadrature over $u$ of per-trial densities.
- Series-call counts were hard-coded (`calls = len(rt)`, `calls = data["rt"].size`). They are now measured: the method counts every series evaluation in `SERIES`, and the baseline counts its own in `NP_SERIES`. The measured counts equal the old hard-coded values.
- The held-out score divided the $\beta_1$ error by the $10^{-6}$ tolerance of the exponential-drift check; each error is now scaled by its own tolerance.
- The baseline quadrature grids were centred with the method's $h/Q$; they now use fixed $\pm 6\tau_1$ grids.
- `MODEL_VARIANTS` (unused data in the code) moved into the table above.
- Both marginal evaluators and the quadrature reference omitted the Gaussian regression normaliser $-\tfrac12\log(2\pi\sigma^2)$, so they returned a kernel, not the marginal density; inference on $\sigma$ would have been wrong. Added in all three; with $\sigma$ fixed here the measured scores are unchanged.

## Files

- `wiener_drift_collapse.py`: zero-drift series (cached), drift tilt, exact Gaussian collapse/restoration, exponential-drift quadrature, $\beta_1$ profile posterior, and the series-call counter.
- `harness.py`: independent series and Laplace-transform ground truth, brute-force quadrature references, collapse/restoration/$\beta_1$ checks, baseline mode (`--baseline`), and score.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs. Rows before the "Laplace-transform ground truth" runs predate the fixes above.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
