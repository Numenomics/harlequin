# 36 · Algebraic blow-up samplers

HMC for singular posteriors (bilinear ridges, cusps, degenerate mixtures) run in an $\operatorname{asinh}$ blow-up chart whitened from warmup draws, paired with exact global sign-flip involutions and the exact Jacobian folded into the target.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score $108.9$ held-in / $60.3$ held-out, baseline $19.6$ / $43.7$ |
| Score | Minimum ESS of the invariant observables per 1,000 gradient evaluations, minus $2 \times$ standardized invariant SWD, higher is better |

## The idea

In singular models such as $y \sim \mathcal{N}(uv, \sigma^2)$ or $y \sim \mathcal{N}(x^2 - y^3, \sigma^2)$, the Fisher information is degenerate. The posterior sits on curved ridges that pass through the coordinate axes, so HMC with a single step size struggles to follow both the flat ridge and the sharp transverse wall. Coordinate blow-ups turn multiplicative ridges into nearly flat directions.

`sample_singular_posterior` in `blowup_sampler.py` uses the smooth chart $\theta_i = s_i \sinh(z_i)$, so $z_i \approx \mathrm{sign}(\theta_i) \log(2 \lvert \theta_i \rvert / s_i)$ for large $\lvert \theta_i \rvert$ and a product ridge $uv = c$ becomes close to the line $z_u + z_v = \text{const}$. It then whitens via $z = m + L w$, where $m$ and $L$ are the mean and a regularized Cholesky factor of warmup draws in $z$. Four-leapfrog HMC runs on $w$ with target $\log p(\theta(w)) + \sum_i \log(s_i \cosh z_i) + \log \det L$, interleaved every 25 steps with an exact global sign-flip involution $\theta \mapsto -\theta$.

## Tricks

- Warmup has three stages per chain: 32 HMC steps in the raw chart set the scale $s$ from the draw standard deviations, 32 steps in the first whitened chart refine $m$ and $L$, and 16 final steps tune the step size in the frozen chart. At each chart transition, `theta_curr = theta_of_w(w)` is saved before building the new chart so the chain position in $\theta$-space is preserved continuously.
- `_regularized_chol` detects near-null directions from the warmup covariance in $z$ and floors eigenvalues below $10^{-3}$ of the largest eigenvalue so whitening never divides by near-zero variance.
- `adapt_stage` uses Nesterov dual-averaging toward acceptance rate 0.80 with step size capped at 0.45, and sampling draws a per-step uniform jitter of $\pm 20\%$ around the frozen step size to avoid periodic leapfrog resonances while keeping every transition reversible.
- `involution_step` proposes $\theta' = -\theta$ every 25 sampling steps with exact Metropolis-Hastings acceptance $\min(1, \exp(\log p(-\theta) - \log p(\theta)))$. Because $\theta \mapsto -\theta$ is volume-preserving, chart Jacobians cancel and the whitened covariance $\mathrm{Cov}(-z) = L L^\top$ stays aligned across bilinear sign branches.

## Guarantees

| | |
| :--- | :--- |
| In theory | After warmup, the chart $(s, m, L)$ and base step size are frozen. Both the jittered HMC kernel (with exact chart Jacobian) and the volume-preserving sign-flip involution satisfy exact detailed balance for the original posterior, so draws are exact in the limit of long chains. |
| Where it can break | The global sign-flip move crosses bilinear symmetry branches ($\theta \mapsto -\theta$) without crossing single-coordinate symmetries such as $x \mapsto -x$ on a cusp or label swaps in a mixture. Each chart fit uses 32 warmup draws from one chain, so a poor fit slows mixing without biasing the stationary law. Clipping $z$ to $[-30, 30]$ bounds the chart domain far in the tails. |
| What the harness checks | Zero NaNs and exact output shape `(4, 400, dim)`. Standardized SWD of invariant observables $\le 0.65$ per target against 3,000 reference draws. At most 120,000 evaluations per target and wall time $\le 25$ s. |
| Measured | Invariant ESS per 1,000 evaluations 109.2 held-in and 61.0 held-out. Worst-target standardized SWD 0.242 held-in and 0.499 held-out. 7,756 evaluations per target and wall time 9.25 s. |

## Good to know

- ESS is measured on invariant observables ($uv$, entries of $u v^\top$, $x^2 - y^3$ with $y$, and mixture moments), so slow motion along non-identifiable gauge directions is not penalized.
- The reference draws come from a 140 by 140 grid on the held-in targets and from importance resampling of 50,000 to 60,000 Gaussian proposals on the held-out targets, so the reference has finite-sample noise.
- The $\operatorname{asinh}$ chart is a smooth stand-in for an algebraic blow-up rather than a symbolic resolution of the singular locus.
- The method requires gradients of $\log p$ (`value_and_grad`) and produces no $\log Z$.

## Files

- `blowup_sampler.py`: the blow-up chart, dual-averaging warmup, jittered HMC, and sign-flip involution (`sample_singular_posterior`). This is the file the research loop edits.
- `harness.py`: the four singular targets, their invariants and reference draws, the gates, and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
