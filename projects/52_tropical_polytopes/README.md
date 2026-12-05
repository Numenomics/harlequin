# 52 · Tropical polytopes

Two-stage adaptive importance sampling fits a mixture of rotated asymmetric-Laplace tropical cross-polytopes with a defensive multivariate Student-t floor, returning exact normalized `log_q` and ancestral `sample` for importance sampling on piecewise-linear targets.

| | |
| :--- | :--- |
| Output | Tractable density (`tractable_density`), `sample(n, seed)` and exact `log_q(x)` |
| Exactness tier | `T2`, asymptotically exact via importance sampling |
| Status | Score $0.924133$ held-in / $0.860761$ held-out (baseline $-0.063553$ / $0.080724$) |
| Score | $\operatorname{mean}(\mathrm{ESS}/M) - 0.2\,\operatorname{mean}(\mathrm{SWD}) - 0.1\,\operatorname{mean}(\min(\hat{k}, 2))$, higher is better |

## The idea

A concave piecewise-linear (tropical or max-plus) log-density has the form $-\max_j (a_j^\top x + b_j)$, with convex polytope level sets, sharp cusps, and asymmetric exponential tails. A single Gaussian proposal misses the cusps and can decay faster than the target in the tails, causing infinite importance-weight variance.

`fit_tropical_approx` in `tropical_approx.py` models the target with a mixture of $K = 3$ rotated asymmetric-Laplace densities (`_log_asym_laplace`, `_sample_asym_laplace`). In local orthogonal coordinates $u = (x - \mu_k) Q_k$, each component has negative log-density $\sum_i \max(\alpha_{ki} u_i, -\beta_{ki} u_i)$ up to an exact closed-form normalizer $\sum_i \log(\alpha_{ki}\beta_{ki}/(\alpha_{ki}+\beta_{ki}))$. Each component is a max-plus piecewise-linear tropical cross-polytope over $2^d$ facets. Mixing $K = 3$ components with a defensive multivariate Student-t ($\nu = 4$, weight `DEFENSIVE_EPS = 0.04`) covers multiple tropical chambers and guarantees polynomial tails everywhere.

## Tricks

- Stage 1 draws `N_PILOT = 2048` points from a broad multivariate Student-t pilot ($\nu = 5$, scale `1.6`) instead of a Gaussian, avoiding light-tailed pilot collapse on exponential targets.
- `_weighted_l1_kmeans_init` seeds the $K = 3$ tropical chambers using $L_1$ distances. `_fit_tropical_em` runs weighted EM where `_fit_al_component` computes closed-form weighted MLEs for $(\alpha_{ki}, \beta_{ki})$ and weighted quantile updates at $F(\mu) = \alpha/(\alpha + \beta)$ for the cusps $\mu_k$.
- At each stage, `fit_tropical_approx` compares axis-aligned ($Q_k = I$) and PCA-rotated orthogonal frames by weighted log-likelihood, keeping the rotated frame only when it improves weighted log-likelihood by more than `0.03`.
- Stage 2 draws `N_ADAPT = 2048` fresh points from the Stage 1 tropical proposal (4,096 total evaluations inside the 5,000 budget), pools both stages with the Veach-Guibas balance heuristic (Multiple Importance Sampling), and refits the final mixture.
- Final rates $(\alpha, \beta)$ are scaled by `0.95` and mixed with the 4% Student-t ($\nu = 4$) defensive component (`_make_tropical_proposal`), keeping importance weights bounded and Pareto $\hat{k}$ low.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each asymmetric-Laplace component and the Student-t floor integrate to 1 in closed form, so `log_q` is exact and normalized. With exponential and polynomial tails dominating all four targets, importance sampling is asymptotically exact with finite weight variance. |
| Where it can break | If a target's mass lies far outside the Student-t($\nu = 5$, scale `1.6`) pilot, Stage 1 can miss a distant mode. Targets with more than three distinct chambers or strong nonlinear curvature beyond local rotations may need larger $K$. |
| What the harness checks | `log_q` integrates to 1 within `[0.65, 1.35]` by defensive IS, zero NaNs, resampled SWD and mean error both at most `2.5`, at most 5,000 target evaluations during fitting, and total wall time at most 10 s. |
| Measured | Score `0.924133` held-in (`maxplus_laplace_4d` ESS/M 0.949, $\hat{k} = -0.008$; `skewed_poly_4d` ESS/M 0.927, $\hat{k} = -0.142$) and `0.860761` held-out (`maxplus_funnel_6d` ESS/M 0.843, $\hat{k} = 0.094$; `tropical_mixture_6d` ESS/M 0.915, $\hat{k} = -0.154$), gate pass true, 3.04 s wall time. |

## Good to know

- The method is zeroth-order and calls only `target.log_prob_batch` (4,096 calls per target during fitting, plus 2,048 during harness IS evaluation).
- Reference samples in `harness.py` come from SIR using 16,384 draws from $\mathcal{N}(0, 1.8^2 I)$.
- All four targets are 4D or 6D; in higher dimensions a static Student-t pilot at the origin will suffer weight degeneracy before Stage 2 can adapt.

## Files

- `tropical_approx.py`: two-stage tropical asymmetric-Laplace polytope mixture and Student-t defensive proposal.
- `harness.py`: four piecewise-linear targets, normalization check, IS evaluation, and logging.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
