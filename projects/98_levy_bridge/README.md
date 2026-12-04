# 98 · Heavy-tailed Lévy-bridge samplers

An annealed importance sampler for Cauchy and Student-t targets, meant to replace the Gaussian reference with a heavy-tailed one. Only the Gaussian baseline is built so far.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 0.406 held-in / 0.572 held-out |
| Score | Weight ESS per particle minus $0.5\times$ the relative 99% radius-quantile error minus $0.2\times$ the $\log Z$ error, higher is better |

## The idea

Annealed importance sampling (AIS) and SMC samplers move particles from a reference $p_0$ to the target along the geometric path $p_0^{1-\beta} p^{\beta}$. With a Gaussian $p_0$ and a target with polynomial tails, the ratio $p / p_0$ grows without bound far from the mode. The tails are then reached only by rare particles with huge weights, and the estimate of a tail quantile suffers. The plan in `program.md` is to use a Student-t or $\alpha$-stable reference with a matched tail index, so the importance weights stay bounded at infinity, and to add radial or multiplicative rejuvenation moves.

None of that is in the code yet. `run_levy_bridge` in `levy_bridge.py` is the Gaussian baseline: AIS from $\mathcal N(0, 2.5^2 I)$ over 16 temperatures on the schedule $\beta_t = (t/15)^2$, with 256 particles.

## Tricks

- Adaptive resampling. The sampler resamples systematically when the ESS falls below $0.65M$ and keeps the normalized weights otherwise. $\log Z$ accumulates the log of the weighted mean of each incremental weight, so resampling does not bias it.
- After each reweighting step, 4 vectorized random-walk Metropolis moves with step $0.5/\sqrt d$ rejuvenate the particles at the current tempered density.
- Nothing heavy-tailed is built. The module docstring says the reference is $\mathcal N(0, 2^2 I)$ with MALA moves. The code uses scale 2.5 and random-walk Metropolis, and the gradient that `_log_prior` returns is never used.

## Guarantees

| | |
| :--- | :--- |
| In theory | AIS with Metropolis moves that leave each tempered density invariant gives an unbiased estimate of $Z$ and consistent weighted expectations as the number of particles grows. |
| Where it can break | The Gaussian reference covers the polynomial tails poorly. Far-tail mass is carried by a few particles or missed, so tail quantiles are biased low at finite $M$ and the weight variance can be very large. Short random-walk moves do little to repair this. |
| What the harness checks | Per target, over 3 seeds: $\lvert \overline{\log Z} - \log Z \rvert \le \max(1.5, 3\,\mathrm{sd} + 0.5)$. Finite particles and weights, normalized weights, finite $\log Z$, at most 120,000 target calls per run, total wall time $\le 10$ s. |
| Measured | Held-in: weight ESS 0.848 per particle, relative q99 error 0.843, $\log Z$ error 0.101. Held-out: ESS 0.910, q99 error 0.646, $\log Z$ error 0.073. Wall time 0.14 s. |

## Good to know

- The $\log Z$ is accurate and the tails are not. A relative error of 0.84 on the 99% radius quantile is the dominant penalty in the score.
- The ESS term is the ESS of the returned weights. Those weights are uniform whenever the last step resampled, so a high value says little about how well the particles cover the target.
- The $\log Z$ gate uses 3 seeds and a floor of 1.5 nats. It is loose. The baseline's mean $\log Z$ error is about 0.1 nats against that floor.
- The reference q99 comes from 4,000 exact draws per target. For a Cauchy target that reference quantile has noticeable Monte Carlo error of its own.
- The method needs only the log density. All targets are unimodal elliptical Cauchy or Student-t distributions with $\nu \in \{1, 1.5, 2.5\}$ in 2 to 6 dimensions.

## Files

- `levy_bridge.py`: the sampler, `run_levy_bridge`. This is the file the research loop edits.
- `harness.py`: the heavy-tailed targets with known $\log Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run. It holds only the baseline run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
