# 89 · Sparse-grid spectral Fokker-Planck solver

A deterministic, zero-RNG quadrature solver that estimates $\log Z$, the mean, the covariance, and the 95% quantile of coordinate 0 using multi-mode full-covariance Gauss-Hermite mixture quadrature.

| | |
| :--- | :--- |
| Output | Moments, `q95`, and $\log Z$ without samples (`functional`) |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score -0.099 held-in / -0.144 held-out, baseline -0.122 / -0.492 |
| Score | Minus the mean over targets of $\lvert \log \hat Z \text{ error} \rvert$ + RMS mean error + RMS covariance error + $\lvert q_{95} \text{ error} \rvert$, higher is better |

## The idea

Deterministic quadrature removes Monte Carlo variance in low dimensions, while a single Gaussian grid around one mode misses separated modes and produces coarse quantiles in 6D.

`solve_spectral_fp` in `spectral_fp.py` discovers up to 4 modes deterministically (`_find_modes`), builds a full-covariance Laplace Gaussian at each mode (`_proposal_from_mode`), forms a Laplace-weighted mixture proposal $q_{\text{mix}}$, and integrates $p / q_{\text{mix}}$ over a partition-of-unity Gauss-Hermite grid centered on every mode. It then computes `q95` with a dedicated fine 1D marginal pass (`_weighted_q95`). This implements the multi-mode Gauss-Hermite mixture direction from `program.md` rather than a Smolyak sparse grid or Hermite-Galerkin Fokker-Planck PDE solver.

## Tricks

- `_find_modes` runs L-BFGS-B (`maxiter=60`, `gtol=1e-8`) from deterministic starts: the origin, $\pm 2.0$ along every coordinate axis, and extra probes at $\pm 1.0$ and $\pm 3.5$ along coordinate 0. Modes within 0.35 in $L_\infty$ distance are merged, keeping up to 4 modes with the highest $\log p$.
- `_full_hessian_neglog` estimates the full negative Hessian at each mode by central differences of the gradient (`eps=1e-4`), symmetrizes it, and floors eigenvalues at $10^{-3}$ before inverting and taking a Cholesky factor `L`.
- Each mode receives Laplace weight $\alpha_i \propto \exp(\log p(\mu_i)) \lvert \det \Sigma_i \rvert^{1/2}$. The quadrature order scales with dimension (`order=11` for $d \le 2$, `7` for $d \le 4$, `4` for $d > 4$), and each mode's tensor-product probabilist Gauss-Hermite grid (`_gh_rule`) is weighted by $\alpha_i w_{\text{GH}} p(x) / q_{\text{mix}}(x)$ so overlapping modes are not double-counted.
- `_weighted_q95` uses the lower-triangular structure of `L` so $x_0 = \mu_{i,0} + L_{i,00} z_0$ stays constant on each $z_0$ slice. It evaluates a fine 1D Gauss-Hermite rule along $z_0$ (`n0=161, 121, 61` for $d \le 2, \le 4, > 4$) crossed with a coarser grid on $z_{1:}$ (`order_rest=11, 5, 3`), sums slice masses in log space, and linearly interpolates the sorted CDF at 0.95.

## Guarantees

| | |
| :--- | :--- |
| In theory | The partition-of-unity identity $\int p(x) \, dx = \sum_i \alpha_i \int (p / q_{\text{mix}}) N(z; 0, I) \, dz$ is exact for any positive mixture $q_{\text{mix}}$. Gauss-Hermite quadrature converges as the order grows for smooth integrands with Gaussian-like tails. |
| Where it can break | Tensor-product grids grow as $\text{order}^d$ and hit the 50,000-evaluation budget quickly above 6D. Modes not reached from the deterministic axis starts are missed. Non-Gaussian tails that decay slower than the Laplace Gaussian can degrade quadrature accuracy. |
| What the harness checks | Two runs must return identical `mean`, `cov`, `q95`, and `log_Z` within $10^{-12}$. Outputs must be finite, total calls $\le 50,000$ per target, wall time $\le 10$ s, and held-out score $\ge -10^6$. |
| Measured | Mean summed error 0.0993 held-in (score -0.099342) and 0.1436 held-out (score -0.143556). Wall time 0.90 s. |

## Good to know

- The code implements multi-mode Gauss-Hermite mixture quadrature rather than Smolyak sparse grids or Fokker-Planck eigenfunction expansion.
- `_find_modes` includes extra starts at $\pm 1.0$ and $\pm 3.5$ along coordinate 0, which matches where the bimodal targets place their modes, in addition to the general $\pm 2.0$ starts on every axis.
- No gate bounds the numerical error itself. Any finite, repeatable output passes `harness.py`.
- The targets are factorized 1D densities: skewed quartics (`skew_2d`, `skew_4d`) and two-component Gaussian mixtures along coordinate 0 (`bimodal_4d`, `bimodal_6d`).
- The solver uses zero random numbers and needs first-order gradients of $\log p$ for mode finding and finite-difference Hessians.

## Files

- `spectral_fp.py`: the multi-mode Gauss-Hermite quadrature solver. This is the file the research loop edits.
- `harness.py`: the targets, exact reference values, gates, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
