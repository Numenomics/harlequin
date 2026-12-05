# 77 · Taylor-mode AD radial-ray collapse

Tractable polar importance-sampling proposal built by propagating 1D Taylor series with `jax.experimental.jet` along 128 whitened rays. The proposal uses untruncated Gaussian core-plus-wide components in log-radius $t = \log r$, yielding full support on $r \in (0, \infty)$ and exact analytic normalization.

| | |
| :--- | :--- |
| Output | Tractable density (`tractable_density`): fresh i.i.d. `(samples, log_q)` |
| Exactness tier | `T2`, asymptotically exact via importance sampling |
| Status | Score -1.0475 held-in / -1.6327 held-out (baseline -1.6015 / -2.2404) |
| Score | Mean `is_ess / M` minus 0.1 times mean `min(k_hat, 2.0)` minus 0.2 times mean SWD. Higher is better |

## The idea

In Mahalanobis polar coordinates $\theta = \mu + L (r u)$ with $u \in S^{d-1}$ uniform and $t = \log r$, the 1D radial density along a fixed direction $u$ has log-potential $h(t) = \log p(\mu + e^t L u) + d t$ (folding in the $r^{d-1}$ polar Jacobian and the $dr = r\,dt$ change of variables). Propagating a 2nd-order Taylor series of $r \mapsto \log p(\mu + r L u)$ via `jax.experimental.jet` gives $(g(r), g'(r), g''(r))$ in one forward pass, allowing damped Newton to locate the typical-set shell radius $t^*(u)$ and local radial width $s(u) = (-h''(t^*))^{-1/2}$.

`fit_and_sample` in `jet_radial_collapse.py` runs in four steps:

1. Center and Laplace whitening. It forms two candidate centers (the origin and a 60-step Adam MAP estimate in `_adam_map`) and computes full-matrix finite-difference Laplace whitening $L$ in `_dense_whitening` via `vmap_vag`.
2. Taylor-mode ray collapse. `_make_fit_rays` draws 128 unit directions $U$ and runs 6 damped Newton steps in $t = \log r$ along every ray using `jax.experimental.jet`, recording $(t^*_k, s_k, \log Z_k)$ while metering every ray evaluation through `CountedTarget.log_prob`.
3. Kernel-coupled radial mixture and pilot selection. For each candidate `(mu, L)` and directional coupling $\kappa \in \{0, \max(d/4, 1), \max(d, 8)\}$, `_sample_from_rays` draws pilot samples from the exact untruncated mixture in $t = \log r$ (82% core $\mathcal{N}(t^*_k, s_k^2)$ plus 18% wide $\mathcal{N}(t^*_k, (2.8 s_k)^2)$) weighted by $W_k(u) \propto \exp(\kappa\, u \cdot u_k) Z_k$. Using a dedicated pilot key `k_pilot`, it selects the highest-ESS configuration and runs up to two ESS-gated moment re-whitening rounds on $L$.
4. Unbiased fresh draw. Once `(mu, L, kappa)` and the 128 ray parameters are frozen, `_sample_from_rays` draws `n_samples` fresh i.i.d. points and evaluates their exact normalized `_eval_polar_logq` using an independent PRNG key `k_final`.

## Tricks

- Components in $t = \log r$ are untruncated Gaussians on $(-\infty, \infty)$ (only the Newton center $t^*_k$ is bounded in $[\log 0.02, \log 40]$), so every ray component integrates to 1 analytically on $(0, \infty)$ with no truncation-masking error.
- Splitting the PRNG key into `k_rays`, `k_pilot`, and `k_final` separates model selection and moment re-whitening from the returned samples, eliminating adaptive selection bias.
- `_make_fit_rays` runs once per `(mu, L)` and reuses the fitted ray parameters across all three $\kappa$ values, and `_sample_from_rays` is hoisted to module level so 10D targets share one XLA compilation.
- Every `jet` ray evaluation calls `counted_target.log_prob` alongside `jet.jet` on the underlying `log_prob`, so all ray evaluations and `vmap` pilot evaluations are counted per particle in `CountedTarget`.

## Guarantees

| | |
| :--- | :--- |
| In theory | The polar mixture density $q(\theta)$ has full support on $\mathbb{R}^d \setminus \{\mu\}$ and integrates to 1 analytically for every $\kappa \ge 0$. Returned draws are strictly i.i.d. from the frozen $q$ with exact `log_q`, so importance sampling is asymptotically exact (`T2`). |
| Where it can break | A single-center radial mixture cannot wrap sharply curved banana ridges (`rosenbrock_10d`) or deep funnel necks (`neals_funnel_20d`) as tightly as a nonlinear flow, so SWD remains nonzero on those geometries. |
| What the harness checks | Exact shapes, zero NaNs, finite normalized importance weights, finite Pareto $\hat{k}$ and positive `is_ess`, `gate_tunable_stability` on resampled draws, at most 50,000 target calls per target, and wall time $\le 20$ s. |
| Measured | Held-in mean `is_ess / M` is 0.320, mean $\hat{k}$ is 0.004, mean SWD is 6.8332 (baseline 0.017 / 0.372 / 7.9087). Held-out mean `is_ess / M` is 0.458, mean $\hat{k}$ is -0.209, mean SWD is 10.5571 (baseline 0.011 / 0.812 / 10.8524). Wall time is 13.08 s (11,986 to 15,954 calls per target). Monte Carlo check on 50,000 draws gives $\mathbb{E}_q[g/q] = 1.0010$ and max `log_q` discrepancy $7.1 \times 10^{-15}$. |

## Good to know

- The method requires higher-order AD (`jax.experimental.jet`) on the target `log_prob` plus first-order gradients via `value_and_grad` for Adam MAP and Laplace whitening.
- Held-in targets are `rosenbrock_10d`, `neals_funnel_10d`, and `ill_cond_gaussian_100d`. Held-out targets are `student_t_10d` and `neals_funnel_20d`.
- Earlier `results.tsv` rows from the version with unmasked truncated-normal `comp_logpdf` and reused pilot draws are marked `discard`.

## Files

- `jet_radial_collapse.py`: Adam MAP, dense Laplace whitening, `jax.experimental.jet` ray fitting, and untruncated radial mixture sampler.
- `harness.py`: target suite, `CountedTarget` metering, Pareto $\hat{k}$ and ESS/SWD scoring.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
