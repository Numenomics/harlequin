# 75 · Auction-allocated multi-chain exploration

Eight preconditioned MALA chains that bid, after a short pilot, for a shared pool of extra adaptation steps. The kept draws are pooled with equal weights.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 207 held-in / 222 held-out, baseline 196 / 207 |
| Score | Mean over targets and 3 seeds of the worst per-mode (or core and tail) particle ESS per 1000 target calls, minus $0.5 \times$ SWD. Higher is better |

## The idea

When several chains explore a multimodal or heavy-tailed target, equal compute per chain wastes work on chains that sit in easy regions. `program.md` proposes to allocate compute by an auction and then remove the allocation bias by reweighting. `run_auction_mcmc` in `auction_mcmc.py` avoids the reweighting: the auction allocates only adaptation steps, and every chain keeps the same number of draws.

The 8 chains start at $\pm 2.8 e_i$ for $i = 0, \dots, 7$. Since $d \ge 8$ on all targets, the random start the code draws first is always overwritten. A pilot of 10 Metropolis-adjusted Langevin (MALA) steps tunes each step size toward acceptance 0.574 and sets a diagonal mass per chain from the pilot variances. Each chain then bids with a weighted sum of five needs. One is the relative distance of its acceptance rate from 0.574. The other four are measured against the pool median: short moves, small spread, small maximum radius, and a chain mean close to another chain's. A pool of 140 extra adaptation steps is split in proportion to the bids, capped at 35 per chain, on top of 5 base steps. The 2 highest bidders get a 1.25 times larger step size. All chains then run 128 sampling steps, every one kept, giving 1024 particles with $\log w = 0$.

## Tricks

- The auction changes only tuning before sampling. Equal kept counts per chain make uniform weights correct for the pool, so no reweighting is needed.
- During adaptation each chain refreshes its diagonal mass every 15 steps from its last 60 states, and once more at the end from its last 80.
- The MALA proposal densities use each chain's own step size and mass, so the Metropolis correction is exact for each step.
- All chains advance as one `value_and_grad_batch` call. The harness counts one call per row, so this saves time and no calls.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each MALA step leaves the target invariant. The pooled draws converge to the target as the chains run longer. |
| Where it can break | MALA is local. Which modes get particles depends on the fixed axis starts, and nothing corrects the mode weights. The step size still adapts during the first 25 of the 128 kept steps. A chain with no extra steps has only 15 steps of burn-in before its kept draws. The docstring's "unbiased" means only that the weights add no bias. |
| What the harness checks | No NaNs, finite `log_z_hat`, normalized weights, wall time $\le 10$ s, at most 50,000 target calls per target. Per target, over 3 seeds: the norm of the error of the seed-averaged weighted mean, divided by $\sqrt d$, must be $< 1.0$, and the mean SWD to 2,000 exact reference draws must be $< 5.0$. |
| Measured | SWD 0.599 held-in and 0.630 held-out (baseline 0.648 and 0.701). Largest scaled mean error 0.334 held-in and 0.261 held-out (baseline 0.245 and 0.326). Worst-region ESS per 1000 calls 207.79 and 221.96. Wall time 3.02 s. |

## Good to know

- The ESS in the score is the importance-sampling ESS $1/\sum w_i^2$. With uniform weights it is the particle count in the region. It ignores autocorrelation.
- For the Student-t targets the split is at the median radius, so each half holds 512 particles whatever the chains do, unless repeated states tie at the median. That term is $512 \times 1000 / \text{calls}$, about 400 at the roughly 1,300 calls a run makes. It rewards keeping more draws per call and says nothing about mixing.
- Subtracting that term, the logged numbers imply that the worst Gaussian-mixture mode gets roughly 2 to 3 percent of the particles held-in (25 percent under the true weights) and about 6 percent held-out (17 percent). Particles go to the nearest mode center, and a region with fewer than 4 counts as ESS 1.
- The gates are loose. The SWD is unstandardized with a limit of 5.0. The mean error held-in grew over the baseline and still passed the limit of 1.0. `program.md` calls this gate "zero allocation bias across seeds".
- `log_z_hat` is $\log p$ at the pooled mean plus the log volume of a diagonal Gaussian with the pooled variances. It is a finite placeholder, and the harness never checks it. The sampler needs gradients of $\log p$.

## Files

- `auction_mcmc.py`: the pilot, the auction, the adaptation and the sampling. This is the file the research loop edits.
- `harness.py`: the Gaussian-mixture and Student-t targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
