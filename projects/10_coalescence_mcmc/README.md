# 10 · Coalescence engineering for unbiased MCMC

Coupled MALA chains with the Glynn-Rhee bias correction of Jacob, O'Leary and Atchadé (2020), aimed at short meeting times. Each replicate returns an estimate of the posterior mean.

| | |
| :--- | :--- |
| Output | Replicate estimates scored through the `weighted_particles` harness |
| Exactness tier | `T0`, finite-sample unbiased |
| Status | PoC. Score -4.38 held-in / -2.03 held-out, baseline -22.5 / -20.4 |
| Score | $-\log(1 + \text{mean meeting time}) - 0.5 \times \text{RMSE of the averaged mean}$, higher is better |

## The idea

Two chains $X$ and $Y$ run the same MCMC kernel, $X$ one step ahead. A coupling makes them meet at a random time $\tau$ and stay together. The estimator $\bar X_{k:m} + \sum_{t=k+1}^{\tau - 1} \min(1, \frac{t-k}{m-k+1})(X_t - Y_{t-1})$ is unbiased for $\pi(f)$ from any common starting law, provided each chain has the correct marginal kernel and the sum runs to $\tau$. Short meeting times give cheap replicates with low variance.

`coupling.py` runs an adaptive MALA warmup of 360 steps (step size by Robbins-Monro, a shrunk sample covariance refreshed every 90 steps). It freezes a preconditioned MALA kernel with whitened drift and runs $X$ for 200 more steps with that kernel's proposal. These steps accept every finite proposal (see Guarantees), so they are unadjusted. Then it sets $Y_0 = X_0 + 0.75\,L\xi$ and runs the coupled phase with $k = 80$, $m = 300$ and at most 400 steps.

## Tricks

- The kernel works in whitened coordinates $L^{-1}x$, with $L$ the Cholesky factor of the warmup covariance. The MALA drift is clipped to $\pm\sigma$ per coordinate. The Hastings ratio uses the clipped drift, so the adjusted kernel still targets $\pi$.
- Both chains use the same uniform for the accept step, so once they share a state they stay together.
- $Y_0$ starts close to $X_0$ instead of from an independent draw, so the chains begin inside the coupling radius.
- If the chains have not met by step 150 or 275, $Y$ is reset next to $X$.

## Guarantees

| | |
| :--- | :--- |
| In theory | With correct marginal kernels, a common starting law and the full correction sum up to $\tau$, the estimator is exactly unbiased for any number of steps. |
| Where it can break | The code departs from these conditions in five places. The 200 positioning steps and the single step that puts $X$ one step ahead of $Y$ accept every finite proposal, because their test `u * min(1, alpha) < 1` is always true. Only the coupled phase applies the correct acceptance test to $X$. The reflection coupling uses only the drift difference $(d_x - d_y)/\sigma$ and leaves out the position gap $L^{-1}(x - y)/\sigma$, so $Y$ does not follow the MALA proposal and $Y$'s kernel is not $\pi$-invariant. $Y_0$ does not have the law of $X_0$. The resets at steps 150 and 275 move $Y$ outside its kernel. The correction is cut at $m$, or at $k + 40$ if the chains never meet. What remains is an average of $X$ after about 640 steps, 201 of them unadjusted, plus a correction term with nonzero mean. |
| What the harness checks | 8 replicates per target. On coordinate 0 only, their mean lies within 5 standard errors of the reference mean. Finite estimates and $\tau > 0$. Wall time $\le 20$ s. At most 20,000 evaluations per replicate. |
| Measured | Mean meeting time 54.0 held-in and 6.0 held-out. RMSE of the averaged mean 0.736 held-in and 0.159 held-out. The baseline had $\tau$ 128.8 and 153.2, RMSE 35.2 and 30.8. |

## Good to know

- The short meeting times come partly from the coupling error. When the drift difference is small, $Y$ is offered $X$'s proposal with probability near one, wherever $Y$ is. When both drifts hit the clip, $Y$ is always offered $X$'s proposal.
- The low RMSE is consistent with a well warmed-up $X$ chain. It does not show unbiasedness. The gate tests one coordinate with 8 replicates at 5 sigma, which would not detect a small bias.
- The method needs gradients. It is local and gives no $\log Z$.
- The output is a mean estimate and a meeting time per replicate. The harness does not return or score particles.

## Files

- `coupling.py`: the warmup, the coupled kernel and the estimator. This is the file the research loop edits.
- `harness.py`: the replicates, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
