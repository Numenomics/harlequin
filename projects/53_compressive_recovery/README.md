# 53 · Compressive recovery

Gradient-free Orthogonal Matching Pursuit recovers a sparse quadratic log-density surrogate from 768 uniform design evaluations, turning it into a normalized Gaussian or two-component Gaussian mixture proposal for importance sampling.

| | |
| :--- | :--- |
| Output | Tractable density (`tractable_density`), `sample(n, seed)` and exact `log_q(x)` |
| Exactness tier | `T2`, asymptotically exact via importance sampling |
| Status | Score $0.864490$ held-in / $0.983349$ held-out (baseline $0.840048$ / $0.679030$) |
| Score | $\operatorname{mean}(\mathrm{ESS}/M) - 0.2\,\operatorname{mean}(\mathrm{SWD})$, higher is better |

## The idea

When a smooth log-density depends on only a sparse set of quadratic interactions, regressing $\log p(x)$ on monomials $[1, x_i, -\tfrac{1}{2} x_i^2, -x_i x_j]$ recovers the precision matrix and mode without gradients. Projecting the recovered precision matrix onto positive eigenvalues yields a closed-form normalized Gaussian proposal.

`fit_compressive_bayes` in `compressive_bayes.py` draws `n_fit = 768` uniform design points on $[-2.5, 2.5]^d$ and evaluates `target.log_prob_batch` once (reserving 1,024 of the 2,000 evaluation budget for importance sampling). It splits the design 75/25, runs `_omp` to order the quadratic basis columns, sweeps sparsity levels $k$ along the OMP path by holdout BIC, and compares diagonal, sparse OMP, and full-quadratic candidates before refitting on all 768 points. If design residuals indicate an unmodeled second mode, `_try_second_mode` fits a local OMP Gaussian and accepts the two-component mixture only when it raises design-point IS ESS by at least 5%.

## Tricks

- `_omp` normalizes basis columns for correlation ranking and solves each support step with a `1e-3` ridge term, stopping early when residual standard deviation drops below $10^{-6}$ of the target spread.
- Sparsity selection sweeps `k` from `min(2 * dim + 1, len(omp_order))` up to `max(2 * dim + 2, 3 * p // 4)` along the OMP ordering and picks the support minimizing holdout BIC (`n_va * log(mse) + k * log(n_va)`).
- Candidate selection keeps the diagonal precision unless a richer (`omp` or `full`) candidate both wins BIC and cuts holdout MSE by more than 25%.
- `_coeffs_to_gaussian` clamps precision eigenvalues at `0.05`, clamps `mu` within `5.0` of the design center, and clips covariance eigenvalues to `[1e-3, 36.0]` so `log_q` is always finite and normalized.
- `_try_second_mode` uses `max_terms_local` from the selected OMP sparsity, catches `np.linalg.LinAlgError`, weights modes by Laplace evidence (`lp + 0.5 * logdet`, using 2 extra evaluations), and draws mixture counts via `binomial(n, w2)`.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both the single Gaussian and two-component Gaussian mixture have exact closed-form normalizers, so importance sampling is asymptotically exact whenever the proposal covers the target support. |
| Where it can break | The uniform design box `[-2.5, 2.5]^d` misses targets whose mass sits outside that cube and scales poorly in high dimension. A Gaussian proposal has lighter tails than heavy-tailed targets, which can inflate importance-weight variance. |
| What the harness checks | Zero gradient calls (`grad_count == 0`), at most 2,000 total evaluations (fitting plus `M_IS = 1024` IS draws), `log_q` integrates to 1 within `[0.75, 1.25]`, zero NaNs, resampled SWD and mean error both at most `2.5`, and wall time at most 10 s. |
| Measured | Score `0.864490` held-in (`sparse_poly_2d` ESS/M 0.809, SWD 0.146; `bimodal_trig_3d` ESS/M 0.968, SWD 0.092) and `0.983349` held-out (`coupled_ridge_3d` ESS/M 1.000, SWD 0.061; `anisotropic_4d` ESS/M 1.000, SWD 0.106), 1,792 total evaluations per target, 0.04 s wall time. |

## Good to know

- Both held-out targets (`coupled_ridge_3d` and `anisotropic_4d`) are exact multivariate Gaussians with sparse off-diagonal precision entries, which is why quadratic recovery reaches `ESS/M = 1.000` on held-out.
- The method is strictly zeroth-order (`allow_grad = False`); `harness.py` raises `PermissionError` if gradients are requested.
- On the four harness targets, the residual mixture trigger stays inactive because none of the targets has a separated second mode inside `[-2.5, 2.5]^d`; the mixture path only activates when a second local mode improves design-point ESS.

## Files

- `compressive_bayes.py`: gradient-free OMP quadratic recovery, BIC sparsity selection, and optional two-component Gaussian mixture proposal.
- `harness.py`: four gradient-free targets, normalization check, budget-metered IS evaluation, and logging.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
