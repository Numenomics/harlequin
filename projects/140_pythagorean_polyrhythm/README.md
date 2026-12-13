# 140 · Pythagorean prime-harmonic polyrhythmic Lissajous integrators

A finite-sample unbiased (`T0`) estimator of $Z$ (and consistent estimator of posterior means and variances) under a 320-evaluation budget. It traces a single random-phase continuous Lissajous chord at prime-logarithm frequencies $\omega_d = 2\ln p_d$, applies a deterministic raised-cosine Hann mastering taper across antipodal pairs, and reduces moment variance with Stein control variates.

| | |
| :--- | :--- |
| Output | Moments and unbiased $\hat Z$ replicates without samples (`functional`) |
| Exactness tier | `T0`, finite-sample unbiased for $Z$ |
| Status | PoC. Score $-0.064$ held-in / $-0.067$ held-out, baseline $-0.323$ / $-0.452$ |
| Score | Minus the mean over targets of `log_Z_rmse + mean_rmse + var_rmse` across 8 independent replicates, higher is better |

## The idea

Under a 320-call budget in 5 to 8 dimensions, plain Monte Carlo importance sampling has noisy $O(M^{-1/2})$ weight fluctuations, while online adaptive importance sampling breaks finite-sample unbiasedness of $\hat Z$ unless its proposal is frozen independently of the random draws. In acoustics and Lissajous harmonographs, oscillators tuned to $\mathbb Q$-incommensurate frequencies trace a non-repeating space-filling polyrhythm across $[-1, 1]^D$, and multiplying a finite audio frame by a raised-cosine Hann window suppresses $O(1/M)$ boundary beat leakage down to $O(1/M^3)$.

`estimate_polyrhythm_functionals` in `pythagorean_polyrhythm.py` first builds a deterministic Laplace chart $q_0 = \mathcal N(\mu_0, 1.24^2 H_0^{-1})$ from `0` in $16 + 2D \le 32$ calls with zero dependence on the replicate seed. Using the remaining $2M \approx 288$ calls, it draws one uniform phase vector $\phi_0 \sim \mathrm{Unif}([0, 2\pi)^D)$, evaluates the $D$-dimensional Lissajous curve $\cos(n \omega_d + \phi_{0,d})$ at beats $n = 1, \dots, M$ with prime-logarithm frequencies $\omega_d = 2\ln(\text{prime}_d)$, maps each coordinate to $\mathrm{Unif}(0, 1)$ via the exact Chebyshev-arcsine CDF $\arccos(\cdot)/\pi$ and to standard normal $z_n = \Phi^{-1}(u_n)$, pairs antipodal chords $(+z_n, -z_n)$, and weights beat $n$ by the normalized Hann window $w_{\text{Hann}}(n) \propto \sin^2(\pi n / (M + 1))$. Free score outputs supply zero-mean Stein control variates for the posterior mean and variance.

## Tricks

- By unique prime factorization, $\{1, \ln 2, \ln 3, \ln 5, \dots\}$ are linearly independent over $\mathbb Q$, avoiding low-order rational resonances across coordinates; more importantly, for any single beat $n$, $\phi_{0,d} \sim \mathrm{Unif}(0, 2\pi)$ makes $\arccos(\cos(n\omega_d + \phi_{0,d}))/\pi$ strictly $\mathrm{Unif}(0, 1)$ regardless of $\omega_d$.
- Because $q_0$ and the Hann weights $\sum_{n=1}^M w_{\text{Hann}}(n) = 1$ are deterministic constants independent of $\phi_0$, linearity of expectation gives $\mathbb E_{\phi_0}[\hat Z] = \sum_n \tfrac12 w_{\text{Hann}}(n) (\mathbb E[p(x_n^+)/q_0(x_n^+)] + \mathbb E[p(x_n^-)/q_0(x_n^-)]) = Z$ identically at finite $M$!

## Guarantees

| | |
| :--- | :--- |
| In theory | $\hat Z = \exp(\text{out["log\_z"]})$ is an exact finite-sample unbiased estimator of $Z$ (`T0`), so $\mathbb E[\hat Z] = Z_{\text{true}}$. As with any unbiased $\hat Z$, Jensen's inequality gives $\mathbb E[\log \hat Z] \le \log Z$ by $O(\mathrm{Var}(\hat Z)/(2 Z^2))$, and self-normalized Stein-adjusted posterior means and variances have small $O(1/M)$ ratio bias that vanishes as $M \to \infty$. |
| Where it can break | The deterministic tuning chart runs 10 steps of L-BFGS from the origin and fits a single Gaussian envelope $q_0$. On widely separated multimodal posteriors, L-BFGS locks onto one mode and under-covers distant modes, inflating $\mathrm{Var}(\hat Z)$. Also, $\omega_d / (2\pi) = \ln(p_d)/\pi$: linear independence of $\{1, \ln(p_1)/\pi, \dots\}$ over $\mathbb Q$ is assured constructively for distinct primes against one another ($\sum c_d \ln p_d \ne 0$), whereas algebraic independence with $\pi$ relies on Schanuel's conjecture (irrelevant to `T0` unbiasedness, which follows from $\phi_0 \sim \mathrm{Unif}[0, 2\pi)^D$ alone). |
| What the harness checks | 8 independent replicates per target, `check_unbiased_z(rep_lz, true_log_z, tol_sigma=3.5)` in $Z$-space on every target, `gate_tunable_stability` on means and variances, at most 320 calls per replicate, wall time $\le 10$ s. |
| Measured | Held-in: total error 0.0639, $\log Z$ RMSE 0.0327 nats (down $4.8\times$ from 0.1582 on plain MC baseline). Held-out: total error 0.0673, $\log Z$ RMSE 0.0368 nats (down $5.8\times$ from 0.2119). All four targets pass `check_unbiased_z`. Wall time 1.62 s across 32 total runs. |

## Good to know

- Every benchmark target has a non-zero ground-truth $\log Z$ computed to 13+ digits via tensor Gauss-Hermite quadrature in rotated coordinates, so returning $\log \hat Z = 0$ fails `check_unbiased_z` immediately.

## Files

- `pythagorean_polyrhythm.py`: seed-independent Laplace tuning chart, prime-logarithm Lissajous arcsine chords, Hann windowing and Stein moment control variates (`estimate_polyrhythm_functionals`). Editable.
- `harness.py`: four 5D–8D rotated anharmonic/skewed targets with non-zero $\log Z$, 8-replicate `T0` unbiasedness audit and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
