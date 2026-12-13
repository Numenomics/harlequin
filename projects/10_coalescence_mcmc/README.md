# 10 · Coalescence engineering for unbiased MCMC

Coupled HMC and two-scale maximal-reflection MALA with the untruncated Glynn-Rhee bias correction of Jacob, O'Leary and Atchade (2020). Each replicate returns an unbiased estimate of the posterior mean and its meeting time.

| | |
| :--- | :--- |
| Output | Replicate estimates scored through the `weighted_particles` harness |
| Exactness tier | `T0`, finite-sample unbiased |
| Status | Pass. Score -14.87 held-in / -3.52 held-out, baseline -22.46 / -20.45 |
| Score | $-\log(1 + \text{mean meeting time}) - 0.5 \times \text{RMSE of the averaged mean}$, higher is better |

## The idea

Two chains $X$ and $Y$ run the same $\pi$-invariant MCMC kernel with $X$ one step ahead of $Y$. A coupling brings them to the same state at a random meeting time $\tau$ and keeps them together afterward. From any common starting distribution $\pi_0$, the estimator $\bar X_{k:m} + \sum_{t=k+1}^{\tau - 1} \min(1, \frac{t-k}{m-k+1})(X_t - Y_{t-1})$ has exact expectation $\pi(f)$ in finite time.

`coupled_mala_estimator` in `coupling.py` runs a 55-step adaptive diagonal HMC pilot (`_pilot_warmup`) to fit a frozen mean $\mu_0$, shrunk covariance $\Sigma_0$, and HMC step size. Conditioned on this pilot, it freezes `_FrozenKernel` and draws $X_0$ and $Y_0$ independently from the same Gaussian $\pi_0 = N(\mu_0, 0.05^2 \Sigma_0)$. It advances $X$ one step with `step_single` under the exact Metropolis-Hastings test, then runs `step_coupled` until both chains meet and $t \ge m$ ($k = 50$, $m = 180$).

## Tricks

- `_FrozenKernel` mixes synchronous preconditioned HMC (probability 0.50, 5 leapfrog steps) with two-scale maximal-reflection MALA in whitened coordinates $L^{-1}x$ (two step scales proportional to the pilot HMC step size, with drift clipped to $\pm 1.5\sigma$). Synchronous HMC contracts the gap along curved valleys, and reflection MALA coalesces the chains once they are close.
- The reflection coupling computes the exact whitened mean difference $\beta = (L^{-1}(x - y) + d_x - d_y) / \sigma$, so both proposal marginals match the exact MALA proposal law.
- Both chains share one uniform draw for the Metropolis-Hastings step, so once $X_t = Y_{t-1}$ they stay identical forever.
- The loop runs until meeting without rescue resets or truncation of the Glynn-Rhee sum, raising `ValueError` if `max_steps = 2000` is reached.

## Guarantees

| | |
| :--- | :--- |
| In theory | Conditioned on the frozen pilot parameters, $X_0$ and $Y_0$ share the same law $\pi_0$, each marginal kernel preserves $\pi$ via exact Metropolis-Hastings, and the full Glynn-Rhee sum runs to $\tau$. By the law of total expectation, each replicate is unbiased for $\pi(f)$. |
| Where it can break | On curved valleys like 10D Rosenbrock, rare long meeting times inflate the variance of the bias-correction sum. If a replicate fails to meet within `max_steps = 2000` or exceeds `MAX_EVALS_PER_REPLICATE = 20000`, the run fails rather than returning a biased truncation. |
| What the harness checks | 16 replicates per target, testing all coordinates with `gate_t0_finite_unbiased` at `tol_sigma = 4.0`, plus a 20-replicate check on a randomized 5D rotated Gaussian at `tol_sigma = 3.8`. Finite estimates, $\tau > 0$, wall time $\le 20$ s, and at most 20,000 evaluations per replicate. |
| Measured | Mean meeting time 72.5 held-in and 17.5 held-out. Mean RMSE 21.15 held-in and 1.21 held-out. Wall time 14.08 s. The baseline had meeting times 128.8 and 153.2 and RMSE 35.18 and 30.82. |

## Good to know

- Gradients are clipped to $[-100, 100]$ inside `_value_and_grad`. This keeps both the leapfrog map (shear transformations remain volume-preserving and time-reversible) and the MALA Hastings ratio exact for the true target density.
- The method needs first-order gradients, explores locally, and does not estimate $\log Z$.
- The output is a mean estimate and a meeting time per replicate, not a particle cloud.

## Files

- `coupling.py`: pilot warmup, `_FrozenKernel`, and `coupled_mala_estimator`.
- `harness.py`: target splits, 5D synthetic Gaussian T0 check, gates, and scoring.
- `program.md`: research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
