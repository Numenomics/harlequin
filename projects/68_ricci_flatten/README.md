# 68 · Discrete Ricci-flow posterior flattening

A sampler that fits a lower-triangular flattening diffeomorphism to the target and runs Hamiltonian Monte Carlo (HMC) in the flattened coordinates with an exact Jacobian and Metropolis correction.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 450.96 held-in / 507.55 held-out, baseline -4.01 / -7.83 |
| Score | Mean minimum split-ESS per 1000 target calls minus 0.5 times mean SWD, higher is better |

## The idea

Neal's funnel and the Rosenbrock banana have curvature that changes by orders of magnitude across the support. One Euclidean HMC step size cannot fit both the neck and the mouth of a funnel. Pulling the target back through a diffeomorphism $\theta = \phi(z)$ gives $\log p_z(z) = \log p(\phi(z)) + \log \lvert \det J_\phi(z) \rvert$. When $p_z$ is close to standard normal, a single step size works across the support.

`sample_ricci_flatten` in `ricci_flatten.py` fits a lower-triangular map `phi` by variational ELBO optimization (`_fit_triangular`), freezes the parameters, runs vectorized HMC in $z$ space (`_hmc_z`), and maps the kept draws back through `phi`. The code uses ELBO-fitted triangular transport rather than discrete Ricci curvature flow.

## Tricks

- `phi` sets $\theta_0 = \mu_0 + s_0 z_0$ and $\theta_i = \mu_i + c_i z_{i-1} + q_i z_{i-1}^2 + \exp(a_i z_0 + s_i) z_i$ for $i \ge 1$. The quadratic shift on $z_{i-1}$ tracks Rosenbrock ridges, and the exponential scale on $z_0$ gives Neal's funnel a non-centered parameterization.
- Because `phi` is lower-triangular, `log_det_J` evaluates $\log s_0 + \sum_{i \ge 1} (a_i z_0 + s_i)$ in $O(D)$ time. `pullback_grad` computes the exact gradient $\nabla_z \log p_z(z)$ in closed form from $\nabla_\theta \log p(\phi(z))$.
- `_fit_triangular` minimizes $\mathrm{KL}(N(0, I) \parallel p_z)$ over $2 + 5(D - 1)$ parameters with analytic gradients and Adam for 40 iterations (`n_fit_iters=40`, `lr=0.06`) on a fixed common-random-numbers batch of 12 standard normal draws (`n_probe=12`). That stage costs 480 metered `value_and_grad` calls before sampling starts.
- All map parameters are frozen before `_hmc_z` runs. Sampling uses 4 chains (`n_chains=4`), 40 warmup iterations (`n_warmup=40`), 400 kept iterations (`n_samples=400`), 2 leapfrog steps (`n_leapfrog=2`), and step size `eps=1.0`, for about 4000 total target calls per target out of the 50,000 limit.
- If `_fit_triangular` raises an exception, `sample_ricci_flatten` falls back to the identity map `_new_params(D)`, keeping the Metropolis-corrected HMC kernel exact.

## Guarantees

| | |
| :--- | :--- |
| In theory | `phi` is a smooth diffeomorphism with an exact Jacobian log-determinant and frozen parameters. Reversible leapfrog HMC with Metropolis correction in $z$ space leaves $p_z$ invariant, so $\phi(z)$ leaves the target posterior invariant in the limit of long run time. |
| Where it can break | The triangular family couples $\theta_i$ only to $z_0$ and $z_{i-1}$. Targets with curved dependence on other coordinate orders, strong multimodality, or heavy tails can leave $p_z$ poorly flattened. Because `eps=1.0` and `n_leapfrog=2` are fixed without adaptation, a poor fit causes low acceptance. |
| What the harness checks | At most 50,000 calls per target, no NaNs, every value $\lvert x \rvert \le 10^6$, raw SWD $\le 25$ and mean error per $\sqrt d \le 25$ against cached reference draws, and wall time $\le 10$ s. |
| Measured | Held-in: 455.88 ESS per 1000 target calls, mean SWD 9.84. Held-out: 516.63 ESS per 1000 target calls, SWD 18.15. Wall time 4.09 s (4 chains of 400 draws). |

## Good to know

- The code implements ELBO-fitted triangular transport from `program.md`, not discrete Ricci curvature flow.
- Every target evaluation in `_fit_triangular` and `_hmc_z` goes through `counted_target.value_and_grad`, so the method needs first-order gradients of $\log p$.
- SWD is in raw target units. Because the funnel coordinates scale with $e^{v/2}$, raw SWD stays large (9.84 held-in, 18.15 held-out) even when ESS per 1000 calls exceeds 450, and the SWD gate of 25 is loose.
- `harness.py` does not test the Jacobian formula or detailed balance directly. It checks finiteness, call budget, stability, SWD, mean error, and wall time.
- The targets are `neals_funnel_10d` and `rosenbrock_10d` held-in, and `neals_funnel_20d` held-out.
- The sampler is local and gives no estimate of $\log Z$.

## Files

- `ricci_flatten.py`: the triangular diffeomorphism fitter and z-space HMC sampler. This is the file the research loop edits.
- `harness.py`: the target list, gates, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
