# 96 · Zero-waste warmup and rejected-trajectory recycling

A post-processor that turns a full HMC trace into weighted particles, meant to reuse warmup draws and rejected proposals without bias. The code is still the baseline: it keeps the post-warmup draws with equal weights.

| | |
| :--- | :--- |
| Output | Weighted particles, no $\log Z$ (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score -0.231 held-in / -0.082 held-out |
| Score | Minus the mean over targets of moment MSE + quantile MSE, higher is better |

## The idea

An HMC run throws away its warmup and its rejected proposals. The brief asks to recycle them. Rao-Blackwellized Metropolis-Hastings replaces each term $f(x_t)$ of an average by $(1 - \alpha) f(x_{\text{cur}}) + \alpha f(x_{\text{prop}})$, which uses the rejected proposals at no extra cost. A stationarity test (split-$\hat R$, Geweke, tail ESS) would decide which tail of the warmup is safe to keep. The title also names MBAR reweighting. None of that is built yet.

The harness generates the trace itself and passes it in. The function `recycle_trace` receives `warmup_draws`, `post_draws`, `proposed_draws`, `accept_probs` and `log_p_vals`. The baseline drops everything except `post_draws` and gives each of the 480 draws weight $1/480$.

## Tricks

- Nothing is built beyond the standard estimator. The warmup, the proposals and the acceptance probabilities are discarded.

## Guarantees

| | |
| :--- | :--- |
| In theory | Post-warmup HMC averages converge to posterior expectations as the chains grow. Rao-Blackwellized recycling keeps that limit and lowers variance. Including warmup draws adds bias unless they are already stationary. |
| Where it can break | The harness starts every chain at $N(2.5, 0.4^2)$ per coordinate, far from the posterior, with only 80 warmup iterations. If warmup is too short, the first post-warmup draws are still biased and the baseline keeps them. |
| What the harness checks | Finite particles and weights, weights non-negative and summing to 1. Per target, moment MSE $\le 0.35$ and quantile MSE $\le 0.25$. Wall $\le 10$ s. |
| Measured | Held-in: moment MSE 0.185, quantile MSE 0.046. Held-out: moment MSE 0.055, quantile MSE 0.027. Wall 0.11 s. |

## Good to know

- The trace is one fixed run per target with a fixed seed: 4 chains, 80 warmup and 120 sampling iterations, 5 leapfrog steps. The "MSE" is the squared error of that one run, so the score has no average over replicates and can reward luck on a single seed.
- Moment MSE is the mean squared error of the per-coordinate means plus that of the per-coordinate variances. Quantile MSE covers the 10%, 50% and 90% quantiles of every coordinate. All are against 4000 exact reference draws.
- `log_p_vals` holds $\log p$ at the current state only, not at the proposal. A recycler cannot reweight a proposal by its density without its own target calls, and `recycle_trace` has no access to the target.
- Targets: a 2D banana, correlated Gaussians in 6D and 10D, and a 5D Student-t with 6 degrees of freedom.
- The baseline has no failure signal. It does not check whether the chains have mixed.

## Files

- `zero_waste_recycle.py`: the recycler. This is the file the research loop edits.
- `harness.py`: the targets, the HMC trace generator, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
