# 101 · Continuous WISH

Evidence estimation and Tier-2 exact posterior sampling on $[0, 1]^d$ using independent random Fourier-parity constraints, constrained multi-start optimization, and defensive Student-t importance resampling within a metered 20,000-evaluation budget.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.0082 held-in / -0.0399 held-out, baseline -0.4227 / -0.2102 |
| Score | Minus the sum of mean $\lvert \widehat{\log Z} - \log Z \rvert$ and mean SWD to exact draws, higher is better (0 is perfect) |

## The idea

WISH (Weighted-Integrals-And-Sums-By-Hashing) estimates an integral by taking maxima under random parity constraints that each cut the domain volume in half. The median maximum $M_k$ at depth $k$ estimates the likelihood quantile at volume $2^{-k}$, and a Riemann-Stieltjes layer-cake sum over depths gives $\log Z$ up to a constant factor. In continuous space on $[0, 1]^d$, each constraint has the form $\cos(w_j^\top u + \varphi_j) \ge 0$ with a random unit direction scaled to several cosine periods and a uniform phase $\varphi_j$.

`solve_evidence_and_posterior` in `continuous_wish.py` draws fresh independent $(W_t, \varphi_t)$ hash families for each replicate $t \in \{1, 2\}$, verifies volume halving by Monte Carlo, and runs batched Adam with a smooth parity barrier across depths $k = 0 \dots 8$ to build the median WISH layer-cake estimate `wish_log_z`. It then refines the top deduplicated seeds without constraints, estimates local Hessians via reverse-mode finite differences (`_laplace_mixture_fd`), and constructs a defensive mixture proposal of 97% multivariate Student-t ($\nu = 6$, covariance inflated by $1.15\times$) and 3% uniform on $[0, 1]^d$. `_defensive_student_t_polish` evaluates exact importance weights $w_i \propto L(x_i)\mathbf 1_{[0,1]^d}(x_i) / q(x_i)$ for the remaining evaluation budget, returns the IS evidence estimate (falling back to `wish_log_z` only if non-finite), and draws 4,000 posterior samples via systematic importance resampling (`_systematic_resample`).

## Tricks

- Each replicate samples a fresh independent $(W_t, \varphi_t)$ via `_sample_verified_hash` and checks cell volumes with 80,000 Monte Carlo probes (zero target evaluations), raising frequency by $1.5\times$ up to 4 times until every depth is within 0.04 of $2^{-k}$.
- Local Hessians use reverse-mode finite differences of `jax.grad` instead of `jax.hessian`, which stays compatible with `MeteredTarget` (`custom_vjp`) and costs $d + 1$ gradient evaluations per mode.
- The 97% Student-t ($\nu = 6$) plus 3% uniform defensive proposal covers $[0, 1]^d$ with heavy tails, keeping importance weights bounded on non-Gaussian targets such as `unit_cube_student_t_4d` ($\nu = 3.5$).
- `_defensive_student_t_polish` calls `log_lik_fn` only on proposal points that fall inside $[0, 1]^d$, setting outside points to $-\infty$ at zero evaluation cost while keeping the normalizing constant over $\mathbb R^d$ exact.
- Returned posterior draws come from systematic importance resampling on `(x_in, w_in)` rather than raw uncorrected Laplace draws.

## Guarantees

| | |
| :--- | :--- |
| In theory | Importance sampling with a defensive proposal whose support covers $[0, 1]^d$ gives an unbiased estimate of $Z$ and consistent $\log Z$ and SIR posterior draws as sample size grows, on both Gaussian and non-Gaussian targets. |
| Where it can break | If a sharp isolated mode is missed by all constrained MAP seeds, the 3% uniform defensive component still keeps the estimator consistent in the limit, though finite-sample variance can be high under a 20,000-evaluation cap. |
| What the harness checks | `MeteredTarget` enforces at most 20,000 target evaluations per problem (counting every `vmap` element and gradient). Draws must lie in $[0, 1]^d$ with zero NaNs, $\lvert \widehat{\log Z} - \log Z \rvert \le 2.5$, SWD $\le 1.0$, mean error $\le 1.0$ against 2,000 exact draws across 5 targets (including non-Gaussian `unit_cube_student_t_4d`), and total wall time $\le 20$ s. |
| Measured | Held-in: mean $\log Z$ error 0.0032, mean SWD 0.0051 (score -0.0082). Held-out: mean $\log Z$ error 0.0259, mean SWD 0.0139 (score -0.0399). Wall time 9.07 s. |

## Good to know

- `harness.py` now includes `unit_cube_student_t_4d` (exact analytical truncated 4D product Student-t with $\nu = 3.5$) on the held-out split to catch uncorrected Gaussian Laplace approximations.
- Old `results.tsv` runs that returned uncorrected Laplace draws or bypassed evaluation metering are marked `discard`.
- The solver requires `log_lik_fn` as a JAX function with reverse-mode gradients and assumes a uniform prior on $[0, 1]^d$.

## Files

- `continuous_wish.py`: Continuous WISH solver (`solve_evidence_and_posterior`).
- `harness.py`: 5 unit-cube targets with exact $\log Z$, `MeteredTarget` budget cap, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs (superseded unmetered runs marked `discard`).

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
