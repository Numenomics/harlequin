# 67 · Space-filling-curve 1D collapse

Gradient-free importance sampling from a Gaussian proposal fitted by density-weighted least squares to $\log p$ values on a Hilbert-ordered Sobol design, refined by a 16-cell piecewise-constant correction along a Skilling-Butz Hilbert curve.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact (after importance sampling) |
| Status | PoC. Score 0.595 held-in / 0.981 held-out, baseline 0.191 / 0.012 |
| Score | IS-ESS / M minus 0.2 times SWD, averaged over targets. Higher is better, and 1 is the ceiling |

## The idea

A space-filling curve such as the Hilbert curve maps $[0, 1]$ onto $[0, 1]^d$ while preserving locality, turning a $d$-dimensional density into a one-dimensional density along the curve index. Under a Gaussian preconditioner $q_0 = N(\mu, P^{-1})$, the coordinate-wise normal CDF $v = \Phi(z)$ is uniform on $[0, 1]^d$, so each of the $2^4 = 16$ leading-bit Hilbert cells carries mass exactly $1/16$.

`fit_hilbert_qmc` in `hilbert_collapse.py` fits $q_0$ from 1,024 scrambled Sobol points in $[-4, 4]^d$ using only `target.log_prob_batch` (zero gradients). A second batch of 2,048 Sobol points estimates max-shifted importance ratios inside each of the 16 Hilbert cells. When any cell deviates from uniform by more than 5%, the proposal reweights $q_0$ by $16 \lambda_k$ inside cell $k$ and draws 4,096 distinct stratified QMC points with exact normalized $\log q$.

## Tricks

- `_fit_quadratic_gaussian` fits a full quadratic $c + b^\top x + \sum_{i \le j} a_{ij} x_i x_j$ weighted by $(1 + 0.25(\max y - y_i))^{-1}$. On exact Gaussians any positive weights recover $(\mu, P)$ exactly; on heavy-tailed targets such as `student_like_6d` the weights emphasize curvature near the mode instead of the far corners of $[-4, 4]^d$.
- Eigenvalues of the recovered precision matrix $P$ are clipped to $[10^{-3}, 10^6]$ before Cholesky factorization so non-concave or indefinite fits never raise `LinAlgError`.
- In step 2, `lw_ad = lp_ad - lq0_ad` is shifted by `np.max(lw_ad)` before `np.exp(np.clip(lw_ad, -60.0, 0.0))`, keeping the cell-mass estimates invariant to any additive normalizing constant in $\log p$.
- Cell weights $\lambda_k$ are shrunk halfway (`_SHRINK = 0.5`) toward uniform $1/16$. Because each Hilbert cell has exact mass $1/16$ under $q_0$, multiplying $q_0$ by $16 \lambda_k$ keeps $\int q(x)\,dx = 1$ exactly.
- When `use_cells` is active, `fit_hilbert_qmc` draws `n_k` distinct points per cell from an oversampled scrambled Sobol pool (topping up with uniform rejection draws in that cell if needed) instead of resampling with replacement, avoiding duplicate points.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with exact normalized $q > 0$ is consistent as $M \to \infty$ whenever $p/q$ has finite variance. |
| Where it can break | The base preconditioner is a single Gaussian. Multimodal targets or targets with much heavier tails than Gaussian (low $\nu$ Student-t) can produce high-variance importance weights that a 16-cell piecewise-constant Hilbert reweighting only partially corrects. |
| What the harness checks | Zero gradient calls (`allow_grad=False`, gradient methods raise `PermissionError`). At most 10,000 evaluations per target. No NaNs. Exact `log_q` normalization via $\mathbb{E}_{x \sim q}[g(x)/q(x)] \in [0.75, 1.25]$ against a fitted reference Gaussian $g$. After IS resampling, SWD $\le 5.0$ and mean error per $\sqrt{d} \le 5.0$ against 1,024 reference draws. Wall time $\le 10$ s. |
| Measured | Held-in score 0.595054 (`hi_ess=0.620`, `hi_swd=0.1264`), held-out score 0.981389 (`ho_ess=1.000`, `ho_swd=0.0931`), gate pass `True`, wall time 0.06 s. |

## Good to know

- `harness.py` includes three rotated Gaussians (`corr_4d`, `aniso_8d`, `corr_10d`) and one 6D multivariate Student-t target (`student_like_6d`, $\nu = 8$). The Hilbert 16-cell correction activates on `student_like_6d` and stays off on the three exact Gaussians.
- `fit_hilbert_qmc` is strictly zeroth-order and uses 3,072 of the 10,000 allowed `log_prob_batch` evaluations per target.
- The ESS calculation in `harness.py` treats QMC points as independent draws.

## Files

- `hilbert_collapse.py`: Skilling-Butz Hilbert indexing, weighted quadratic fit, Hilbert-cell reweighting, and stratified QMC sampler.
- `harness.py`: gradient-free targets (including 6D Student-t), normalization and T2 gates, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
