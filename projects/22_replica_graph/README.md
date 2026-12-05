# 22 · Graph-structured non-reversible replica exchange

Connected non-reversible parallel tempering between a unimodal Gaussian reference and the target across 12 replicas, combining Deterministic Even/Odd (DEO) adjacent swaps with periodic 2-hop chord edges and an adaptive communication-barrier ladder.

| | |
| :--- | :--- |
| Output | Correlated draws from the $\beta = 1$ replica (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.117 held-in / -0.113 held-out, baseline -0.255 / -0.492 |
| Score | Round-trip rate $- 2 \times$ mode-weight TVD $- 0.2 \times$ SWD, higher is better |

## The idea

Parallel tempering connects separated modes by running $K$ replicas along $\pi_\beta \propto p_0^{1-\beta} p^\beta$ for $0 = \beta_0 < \beta_1 < \cdots < \beta_{K-1} = 1$ and swapping states across temperature levels. Non-reversible parallel tempering (Syed et al., 2022) replaces random swap proposals with a Deterministic Even/Odd (DEO) schedule so replicas move ballistically across the ladder rather than diffusing.

`run_parallel_tempering` in `replica_graph.py` fits a single unimodal diagonal Gaussian reference $p_0 = \mathcal{N}(\mu_0, \mathrm{diag}(\sigma_0^2))$ via `_fit_unimodal_reference` so tempering stays genuine on multimodal targets. All $K = 12$ replicas stay strictly connected from $\beta = 0$ to $\beta = 1$ through the interior ladder, with no direct hot-cold bypass edge. Replicas exchange states along alternating even/odd adjacent matchings plus periodic 2-hop chord matchings `(k, k + 2)`.

## Tricks

- `_fit_unimodal_reference` runs 16 short clipped gradient ascents (12 steps each) from wide Gaussian starts and sets $p_0$ to a diagonal Gaussian with variance inflated by $+1.5$ (clamped to $[1.0, 36.0]$) to cover all discovered basins without fitting a multimodal mixture.
- Replica 0 ($\beta = 0$) performs an exact Gibbs refresh from $p_0$ every round. Replicas $1$ through $K - 1$ run 2 MALA steps per round inside a single JIT-compiled scan (`_round_local`), caching `(lp_t, g_t)` across swaps so no target gradient is recomputed at round entry.
- `_adapt_betas` equalizes the Syed et al. (2022) communication barrier $\int \sigma_H(\beta)\, d\beta$ across all $K - 1$ intervals twice during the 250-round burn-in (`burn_in // 2` and `burn_in - 1`), then freezes the temperature ladder for all 1,750 production rounds.
- `_attempt_edges` executes Metropolis swaps on disjoint matchings: even adjacent pairs `(0, 1), (2, 3), ...` on even rounds and odd adjacent pairs `(1, 2), (3, 4), ...` on odd rounds, augmented every second cycle with disjoint 2-hop chord edges `(k, k + 2)` that never connect endpoints `0` and `K - 1` directly.
- Round-trip tracking resets at the end of burn-in and counts full hot-to-cold-to-hot traversals across the frozen connected ladder over the 1,750 production rounds.

## Guarantees

| | |
| :--- | :--- |
| In theory | Exact Gibbs refresh at $\beta = 0$, Metropolis-adjusted MALA on $\pi_\beta$, and Metropolis swaps on any disjoint edge matching preserve the product distribution $\prod_k \pi_{\beta_k}$. Because the ladder freezes before production rounds, the cold marginal at $\beta = 1$ targets $p$ asymptotically. |
| Where it can break | On targets with higher communication barriers or sharper modes than `gmm_8mode_20d`, 12 replicas or 2 MALA steps with fixed step schedule $0.55 / \sqrt{0.15 + \beta}$ can suffer low swap or MALA acceptance and slow mode mixing. |
| What the harness checks | Mode-weight TVD $\le 0.25$ and SWD $\le 3.0$ against cached reference draws, no NaNs, at most 120,000 counted calls per target, wall time $\le 15$ s. |
| Measured | Round-trip rate 0.1349 held-in and 0.0811 held-out. Mode-weight TVD 0.0880 held-in and 0.0789 held-out. SWD 0.3780 held-in and 0.1839 held-out. Wall time 8.83 s. |

## Good to know

- The harness trusts the round-trip rate returned by `run_parallel_tempering`. Here it is computed honestly from replica label traversals between $\beta = 0$ and $\beta = 1$ across the connected 12-replica graph during production rounds only.
- Using a unimodal Gaussian reference instead of a multimodal Laplace GMM lowers the raw score compared with independence-MH shortcuts, because replicas genuinely temper across separated modes rather than jumping directly from a matched mixture at $\beta = 0$.
- The sampler requires $\log p$ and its gradient and does not return an estimate of $\log Z$.

## Files

- `replica_graph.py`: unimodal reference fit, adaptive ladder, and connected graph-structured non-reversible PT driver (`run_parallel_tempering`). This is the file the research loop edits.
- `harness.py`: runs the sampler, computes mode-weight TVD and SWD, enforces gates, and scores runs. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
