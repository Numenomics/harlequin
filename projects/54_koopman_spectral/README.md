# 54 · Koopman spectral samplers

Short-burst preconditioned MALA transitions feed ridge-regularized Extended Dynamic Mode Decomposition (EDMD) to extract Perron-Frobenius stationary weights and metastable clusters, building an exact normalized Gaussian and Student-t mixture proposal for importance sampling.

| | |
| :--- | :--- |
| Output | Tractable density (`tractable_density`), `(samples, log_q, log_q_fn)` |
| Exactness tier | `T2`, asymptotically exact via importance sampling |
| Status | Score $-0.124133$ held-in / $-0.103916$ held-out (baseline $-0.190163$ / $-0.122344$) |
| Score | $\operatorname{mean}(\mathrm{ESS}/M) - 0.2\,\operatorname{mean}(\mathrm{SWD}) - 0.1\,\operatorname{mean}(\min(\hat{k}, 2))$, higher is better |

## The idea

A short burst of dispersed Markov chains rarely equilibrates across separated modes, so empirical sample frequencies are biased away from the stationary distribution $\pi$. Fitting a finite-dimensional Koopman matrix $K$ to transition pairs $(\Psi(x_t), \Psi(x_{t+1}))$ approximates the transition operator in an observable dictionary $\Psi$. Its leading left eigenvector $v$ ($\lambda \approx 1$) gives the Perron-Frobenius stationary density ratio $u(x) = \psi(x)^\top G^{-1} v$ relative to the empirical snapshot distribution $\mu$, while leading right eigenfunctions separate metastable basins.

`koopman_importance_sample` in `koopman_sampler.py` runs 8 dispersed MALA chains for 115 steps each (`928` gradient evaluations through `CountedTarget`). `_collect_transitions` adapts step size and a diagonal mass matrix during the first 40 burn-in steps, then freezes both so the remaining 75 steps per chain form time-homogeneous transition pairs. `_fit_koopman` solves the ridge-regularized EDMD regression, `_stationary_weights_from_koopman` computes $u = \Psi(X) G^{-1} v$, `_spectral_cluster_labels` clusters snapshots using slow real right eigenfunctions, and `_build_proposal` turns the weighted clusters into an exact normalized mixture of Gaussians and Student-t components with shared weight `MIX_G = 0.50`.

## Tricks

- `_collect_transitions` initializes four chains at scale `0.8` and four at scale `2.5`, adapts step size by Robbins-Monro toward `0.574` acceptance and a diagonal RMS gradient preconditioner clipped to `[0.1, 10.0]` during burn-in, then freezes both before recording 600 transition pairs.
- `_build_dictionary` combines a constant, standardized coordinates, up to 35 farthest-point RBF centers (bandwidth set to the median squared distance), `min(24, 2 * dim + 8)` random Fourier features, and bounded score projections `g / (||g|| + 1)`.
- `_stationary_weights_from_koopman` solves `(G + reg * I) u_coeff = v` where `G = (1/N) PsiX.T @ PsiX`, clips negative density ratios at 0, normalizes, and blends 85% Perron-Frobenius weights with a 15% uniform floor.
- `_spectral_cluster_labels` selects non-constant real right eigenfunctions with `Re(lambda) >= 0.70` and `|Im(lambda)| <= 0.15` (up to 8) and runs k-means++ in standardized eigenfunction space.
- `_build_proposal` shrinks each cluster covariance toward its local diagonal (`shrink = clip(0.5 * dim / (n_eff + dim), 0.08, 0.55)`), inflates by `1.15`, adds a 12% global Gaussian and an 18% global Student-t ($\nu = 4$) floor alongside local Student-t ($\nu = 5$) mirrors, and passes the single constant `MIX_G = 0.50` to both `_sample_mixture` (using `binomial(n, mix_g)`) and `_make_log_q_fn`.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both `_sample_mixture` and `_make_log_q_fn` use the same `MIX_G = 0.50` and exact normalized multivariate Gaussian and Student-t components, so importance sampling is asymptotically exact. |
| Where it can break | On steep curved targets like `rosenbrock_10d`, 115 MALA steps per chain are too short to traverse the full valley, leaving low ESS and high Pareto $\hat{k}$ (`1.734` on `rosenbrock_10d`). Any mode missed by all 8 initial chains is absent from the proposal. |
| What the harness checks | At most 1,000 gradient/target calls during fitting via `CountedTarget`, `log_q == log_q_fn(samples)` within `1e-6`, bridge-sampling normalization check, zero NaNs, normalized IS weights, and wall time at most 20 s. |
| Measured | Score `-0.124133` held-in (`ESS/M = 0.0692`, `SWD = 0.5174`, $\hat{k} = 0.899$) and `-0.103916` held-out (`ESS/M = 0.0783`, `SWD = 0.5090`, $\hat{k} = 0.804$), `928` fit evaluations per target, `12.28 s` wall time, gate pass true. |

## Good to know

- The method requires gradients (`CountedTarget.value_and_grad`) during fitting; the harness evaluates importance weights with `target.log_prob` after fitting returns.
- Mean Pareto $\hat{k}$ remains above `0.7` (`0.899` held-in, `0.804` held-out), driven largely by `rosenbrock_10d`, so finite-sample IS variance is still high on strongly curved 10D valleys despite the exact proposal density.
- Scores are averaged over 3 replicates on `rosenbrock_10d`, `gmm_4mode_10d`, `eight_schools` (held-in) and `student_t_10d`, `gmm_8mode_20d` (held-out).

## Files

- `koopman_sampler.py`: preconditioned MALA burst, EDMD Koopman operator, Perron-Frobenius weights, spectral clustering, and normalized GMM + Student-t proposal.
- `harness.py`: five benchmark targets, `CountedTarget` budget enforcement, bridge-sampling normalization check, and IS scoring.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
