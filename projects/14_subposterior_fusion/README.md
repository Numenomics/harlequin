# 14 · Non-Gaussian subposterior fusion

A one-shot combiner that turns $K$ sets of shard subposterior draws into 2000 draws of the full-data posterior, using Gaussian Consensus Monte Carlo with a correction for skewed shards.

| | |
| :--- | :--- |
| Output | Fused draws (`mcmc_stream`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score -0.097 held-in / -0.063 held-out, baseline -0.153 / -0.087 |
| Score | $-(\text{SWD} + 0.5 \cdot \text{tail error})$ against full-data NUTS draws, higher is better |

## The idea

In divide-and-conquer MCMC each shard samples $p_k(\theta) \propto p(D_k \mid \theta)\, p(\theta)^{1/K}$, and the full posterior is the product $\prod_k p_k$. Consensus Monte Carlo (Scott et al.) treats each $p_k$ as Gaussian, so the product is Gaussian with precision $\sum_k \Sigma_k^{-1}$ and a precision-weighted mean. That rule is exact for Gaussian shards and goes wrong when the shards are skewed or heavy-tailed. The test problems are built that way: logistic regression and Student-t ($\nu = 3$) regression, with $K = 8, 16, 32$ shards of 80 points, and covariates sorted so the shards are not exchangeable.

`fuse_subposteriors` in `fusion.py` keeps the Gaussian product form. It changes how much each shard counts, and it changes how the output draws are made.

## Tricks

- Skewed shards make the fused product too wide. The product mode lies on the steep flank of each skewed shard, where the local curvature is higher than the shard's global covariance says. The code computes the mean absolute marginal skewness of each shard and multiplies that shard's precision by $1 + 0.45\, g$. The gate $g$ is 0 below a skewness of 0.10 (about twice the sampling noise at 2000 draws) and saturates at 0.25. Near-symmetric shards get the plain consensus answer.
- The mean uses a stronger weight than the covariance. The product mean is computed with precisions scaled by the square of the boost, so concentrated, skewed shards pull the location harder.
- 75% of the output are draws from the fused Gaussian, made from a scrambled Sobol sequence through the inverse normal CDF. This cuts Monte Carlo noise in the emitted set.
- The other 25% are classic consensus draws: for each index $i$, the precision-weighted average of the $i$-th draw of every shard. These keep some of the non-Gaussian shape of the shard draws.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact only when every subposterior is Gaussian. Otherwise the output is a Gaussian-type projection of the product with a gap that does not vanish as the number of draws grows. |
| Where it can break | Strongly non-Gaussian or multimodal shards. The skew boost is a heuristic with constants fit on the held-in problems. It moves the width and location of a Gaussian and cannot model skewed or heavy tails in the product. |
| What the harness checks | Output shape `(2000, D)`, no NaN or Inf, total wall time $\le 10$ s over all 6 problems. There is no accuracy gate. |
| Measured | SWD 0.019 held-in and 0.007 held-out (raw parameter units). Tail error at the 5% and 95% quantiles 0.157 held-in and 0.113 held-out, in reference standard deviations. Wall time 1.6 s. |

## Good to know

- It needs only the shard draws. It never evaluates a likelihood or a gradient.
- Most of the gain over the baseline is in the tail error (0.256 to 0.157 held-in). SWD changed little (0.025 to 0.019).
- The output is deterministic: the Sobol engine and the subset choice use a fixed seed 0.
- The SWD is not standardized, so it depends on the scale of each problem. The tail term is standardized.
- Three tried ideas made things worse and were discarded: skew-corrected shard centers, Mahalanobis trimming of shard draws, and sinh-arcsinh importance reweighting.

## Files

- `fusion.py`: the fusion rule. This is the file the research loop edits.
- `harness.py`: loads the cached shards and references, runs the fusion, computes the score and the wall-time gate. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
