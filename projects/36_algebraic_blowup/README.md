# 36 · Algebraic blow-up samplers

HMC for singular posteriors (bilinear ridges, cusps, degenerate mixtures) run in an $\operatorname{asinh}$ chart that is whitened from warmup draws, with the exact Jacobian folded into the target.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 110 held-in / 47.8 held-out, baseline 19.6 / 43.7 |
| Score | Minimum ESS of the invariant observables per 1000 gradient evaluations, minus $2 \times$ standardized invariant SWD, higher is better |

## The idea

In singular models such as $y \sim N(uv, \sigma^2)$ or $y \sim N(x^2 - y^3, \sigma^2)$ the Fisher information is degenerate. The posterior sits on curved ridges that pass through the coordinate axes, and HMC with one step size cannot follow both the flat ridge and the sharp transverse direction. Singular learning theory resolves such singularities with blow-ups, coordinate changes that turn the ridge into something close to a flat direction.

`sample_singular_posterior` in `blowup_sampler.py` uses the smooth chart $\theta_i = s_i \sinh(z_i)$, so $z_i \approx \mathrm{sign}(\theta_i) \log(2 \lvert \theta_i \rvert / s_i)$ for large $\lvert \theta_i \rvert$ and a product ridge $uv = c$ becomes close to the line $z_u + z_v = \text{const}$. It then whitens: $z = m + L w$, with $m$ and $L$ the mean and a regularized Cholesky factor of the warmup draws in $z$. HMC with 4 leapfrog steps runs on $w$ with target $\log p(\theta(w)) + \sum_i \log(s_i \cosh z_i) + \log \det L$.

## Tricks

- Warmup has three stages per chain. 32 HMC steps in the raw chart set the scale $s$ from the draw standard deviations. 32 steps in a first whitened chart give a better $m$ and $L$. 16 more steps tune the step size in the frozen chart. Sampling then runs with every adaptive quantity fixed.
- Degenerate directions are found from the warmup covariance in $z$. Eigenvalues below $10^{-3}$ of the largest are raised to that floor, so the whitening never divides by a near-zero variance.
- The step size is tuned by bisection on whether each step's acceptance probability is above 0.8, and is capped at 0.4. With 4 leapfrog steps, 0.4 is just above a quarter period in a unit-curvature chart. The cap keeps trajectories away from a full period.
- The four chains use step sizes multiplied by 1.0, 1.2, 1.4 and 1.6 (clipped again at 0.4). Each is an exact kernel for the same target, so a chain near a resonance does not spoil the pool.

## Guarantees

| | |
| :--- | :--- |
| In theory | After warmup the chart and step size are fixed, so each chain is HMC with an exact Metropolis correction on a reparametrized target with the exact Jacobian. Draws are exact in the limit of long chains. |
| Where it can break | The sampler is local and has no mode-jumping move. Each chart fit uses 32 warmup draws of one chain. A poor fit slows mixing but does not bias the chain. The code clips $z$ to $[-30, 30]$, which would make the transformed target improper far out, but that region has negligible mass on these targets. |
| What the harness checks | No NaNs and the right shape. Standardized SWD of the invariant observables $\le 0.65$ per target against 3000 reference draws. At most 120,000 evaluations per target, and wall time $\le 25$ s. |
| Measured | Invariant ESS per 1000 evaluations 110 held-in and 48.6 held-out. Worst-target standardized SWD 0.208 held-in and 0.534 held-out. 7692 evaluations per target. |

## Good to know

- The ESS is measured on invariants ($uv$, the entries of $u v^\top$, $x^2 - y^3$ with $y$, and mixture moments), so the sampler is not charged for slow motion along gauge directions or label switches. In the mixture target the swap $(w, \delta) \to (1 - w, -\delta)$ leaves the invariants unchanged, so a chain stuck in one labelling still scores well.
- The held-out SWD of 0.534 is close to the gate of 0.65. The previous run, with step multipliers (1, 1, 1.5, 1.5), had held-out SWD 0.342 and a higher held-out score of 53.6. Only held-in scores guided the choice.
- The reference draws come from a 140 by 140 grid for the held-in targets and from importance resampling of 50,000 to 60,000 Gaussian proposals for the held-out targets. They are not exact.
- The $\operatorname{asinh}$ chart is a smooth stand-in for a blow-up. No algebraic blow-up of the singular locus is computed, and no sign-flip or reflection moves are built.
- The method needs gradients of $\log p$ and gives no $\log Z$.

## Files

- `blowup_sampler.py`: the chart, the adaptation and the HMC sampler (`sample_singular_posterior`). This is the file the research loop edits.
- `harness.py`: the four singular targets, their invariants and reference draws, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
