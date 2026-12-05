# 98 · Heavy-tailed Lévy-bridge samplers

An annealed SMC sampler for Cauchy and Student-t targets that replaces the Gaussian reference with an adapted multivariate Cauchy reference and rejuvenates particles with radial-scaling and heavy-tailed jump moves.

| | |
| :--- | :--- |
| Output | Weighted particles with a $\log Z$ estimate (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Implemented. Score 0.859 held-in / 0.791 held-out (baseline 0.406 / 0.572) |
| Score | Weight ESS per particle minus $0.5\times$ the relative 99% radius-quantile error minus $0.2\times$ the $\log Z$ error, higher is better |

## The idea

With a Gaussian reference $p_0$ on a polynomial-tailed target $p$, the importance ratio $p(x) / p_0(x)$ diverges as $\lVert x \rVert \to \infty$, so rare far-tail particles dominate the weights and tail quantiles are biased low. `run_levy_bridge` in `levy_bridge.py` replaces the Gaussian reference with an adapted multivariate Cauchy distribution ($\nu_0 = 1.0$) whose location and scale matrix come from a quick MAP, finite-difference Hessian, and radial probe in `_fit_levy_reference`. Because $\nu_0 = 1.0 \le \nu$ for every target with $\nu \ge 1$, the ratio $p(x) / p_0(x)$ stays globally bounded in the tails.

The sampler anneals 256 particles along the geometric bridge $\pi_\beta(x) \propto p_0(x)^{1-\beta} p(x)^\beta$ from $\beta = 0$ to $\beta = 1$ using Zhou et al.'s Conditional ESS (`_cess`) to pick each temperature increment $\Delta \beta$. It keeps both `lp_0` and `lp_t` synchronized on every resampling and Metropolis acceptance (fixing a stale-`lp_0` bug in the original baseline). At each temperature, particles move under two exact $\pi_\beta$-invariant kernels: multiplicative radial scaling around the estimated mode and preconditioned Student-t jump random-walk Metropolis.

## Tricks

- `_fit_levy_reference` estimates the mode with L-BFGS-B, computes the negative Hessian via central differences of `value_and_grad_batch`, and probes 8 random whitened directions at radii 2, 5, 12, and 30 to scale the reference covariance $\Sigma_0 = ((\hat\nu + d)/\hat\nu) H_0^{-1}$ while keeping $\nu_0 = 1.0$.
- `_sample_stratified_student_t` draws the initial chi-square radial scale variables from randomized stratified uniform quantiles $U_i \in [i/N, (i+1)/N)$, which preserves exact marginal unbiasedness while reducing Monte Carlo variance on the 99th radius percentile.
- Multiplicative radial-scaling moves propose $x' = \hat\mu + e^s (x - \hat\mu)$ with $s \sim \mathcal{N}(0, \sigma_r^2)$ and exact Jacobian term $+d \cdot s$ in the log acceptance ratio, allowing particles to cross orders of magnitude in radius in one step.
- Preconditioned Student-t ($\nu = 2.0$) jump moves propose symmetric heavy-tailed steps scaled by the Cholesky factor of $\Sigma_0$. Proposal scales update only between temperature steps so every inner kernel is strictly Markovian.
- Total oracle usage is 1,593 to 2,893 target calls per run against the 120,000 budget.

## Guarantees

| | |
| :--- | :--- |
| In theory | Stratified initialization has exact $p_0$ marginals, CESS-scheduled SMC with $\pi_\beta$-invariant Metropolis kernels gives an unbiased estimate of $Z$, and $\nu_0 = 1.0$ keeps $p / p_0$ bounded at infinity for all $\nu \ge 1$. |
| Where it can break | On targets with tail index $\nu < 1$ (heavier than Cauchy), $p / p_0$ would again be unbounded. On multimodal heavy-tailed targets, a single-mode Cauchy reference around one MAP could miss distant modes. |
| What the harness checks | Per target, over 3 seeds: $\lvert \overline{\log Z} - \log Z \rvert \le \max(1.5, 3\,\mathrm{sd} + 0.5)$. Finite particles and weights, normalized weights, finite $\log Z$, at most 120,000 target calls per run, total wall time $\le 10$ s. |
| Measured | Held-in: score 0.859, weight ESS 0.968 per particle, relative q99 error 0.218, $\log Z$ error 0.000. Held-out: score 0.791, ESS 0.905, q99 error 0.227, $\log Z$ error 0.002. Wall time 0.06 s. |

## Good to know

- `_fit_levy_reference` uses first-order gradients (`target.value_and_grad_batch`) for MAP and finite-difference Hessian; the annealing bridge and rejuvenation steps use only `target.log_prob_batch`.
- The four benchmark targets are unimodal elliptical Cauchy and Student-t distributions ($\nu \in \{1.0, 1.5, 2.5\}$) in 2 to 6 dimensions.
- The reference `q99` comes from 4,000 exact draws per target, and with 256 particles the 99th percentile depends on the top 2 to 3 radii, so Cauchy tail-quantile variance remains nonzero even when $q$ matches the target closely.
- The original baseline had a bug where accepted RWMH moves updated `lp_t` without updating `lp_0`, biasing incremental weights at the next temperature; `levy_bridge.py` now updates both together.

## Files

- `levy_bridge.py`: the heavy-tailed Lévy-bridge SMC sampler (`run_levy_bridge`).
- `harness.py`: the heavy-tailed targets with known $\log Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
