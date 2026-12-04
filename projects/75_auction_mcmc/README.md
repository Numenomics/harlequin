# 75 · Auction-allocated multi-chain exploration

A multi-chain project that aims to auction compute among chains on multimodal and heavy-tailed targets. The code so far is an equal-compute bank of MALA chains with uniform weights.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 196 held-in / 207 held-out |
| Score | Mean over targets and 3 seeds of the worst per-mode (or core and tail) particle ESS per 1000 target calls, minus $0.5 \times$ SWD. Higher is better |

## The idea

When several chains explore a multimodal or heavy-tailed target, equal compute per chain wastes work on chains that sit in easy regions. `program.md` proposes to allocate steps by an auction or a Thompson-style rule, then remove the allocation bias with importance reweighting or coupled estimators. None of this is built.

`run_auction_mcmc` in `auction_mcmc.py` runs 8 independent Metropolis-adjusted Langevin (MALA) chains for 160 steps each, with step size $0.35/\sqrt{d}$ and starts drawn from $\mathcal N(0, 1.5^2 I)$. It drops 40 burn-in steps, pools the remaining 960 states and gives them equal log-weights.

## Tricks

- All chains advance as one batch, so each step is one batched `value_and_grad_batch` call.
- Equal compute and equal weights mean the pooled estimator has no allocation bias by construction. Nothing further is built.
- `log_z_hat` is a Laplace-style number: $\log p$ at the pooled mean plus the log volume of a diagonal Gaussian with the pooled variances. It exists to give a finite value. It is not an estimate of $\log Z$ with any accuracy claim.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each MALA chain leaves the target invariant. The pooled draws converge to the target as the chains run longer. |
| Where it can break | MALA is local. With 8 chains of 120 kept steps, chains rarely cross between separated modes, so the mode weights depend on where the chains start. Nothing corrects the mode weights. |
| What the harness checks | No NaNs, finite `log_z_hat`, normalized weights, wall time $\le 10$ s, at most 50,000 target calls per target. Per target, over 3 seeds: the norm of the error of the seed-averaged weighted mean, divided by $\sqrt d$, must be $< 1.0$, and the mean SWD to 2,000 exact reference draws must be $< 5.0$. |
| Measured | SWD 0.648 held-in and 0.701 held-out. Largest scaled mean error 0.245 held-in and 0.326 held-out. Worst-region ESS per 1000 calls 195.89 and 207.14. |

## Good to know

- The ESS in the score is the importance-sampling ESS $1/\sum w_i^2$ of the particles in each region. With uniform weights it equals the particle count in that region. It ignores autocorrelation, so the score measures how evenly particles fall across modes (or across the core and tail split at the median radius), not how well the chains mix.
- Particles are assigned to the nearest mode center. A region with fewer than 4 particles counts as ESS 1, so a missed mode drives the score down.
- The SWD here is unstandardized, in the target's own units, and the gate at 5.0 is loose. The mean-error gate at $1.0$ per coordinate is also loose.
- `program.md` names the gate "zero allocation bias across seeds". The harness tests only the loose mean-error bound above.
- The harness does not check `log_z_hat` against a true value.
- The sampler needs gradients of $\log p$.

## Files

- `auction_mcmc.py`: the multi-chain sampler. This is the file the research loop edits.
- `harness.py`: the Gaussian-mixture and Student-t targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
