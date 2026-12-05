# 75 · Auction-allocated multi-chain exploration

Multi-chain diagonal-preconditioned MALA with a two-stage compute auction across adaptation and sampling. Chains with higher need receive extra adaptation steps and unequal sampling step counts $N_c$, and each particle from chain $c$ carries Horvitz-Thompson log-weight $-\log N_c$ so every chain contributes equal expected mass.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) plus `log_z_hat` |
| Exactness tier | `T2`, asymptotically exact |
| Status | Score 223.40 held-in / 214.09 held-out (baseline 195.56 / 206.79) |
| Score | Worst mode or tail ESS per 1000 target calls minus 0.5 times SWD, averaged over targets. Higher is better |

## The idea

Equal compute across parallel MCMC chains wastes gradient calls on well-mixed chains in crowded modes while lagging or tail-exploring chains remain under-adapted and under-sampled. Giving extra sampling steps to lagging chains without reweighting introduces allocation bias toward those chains.

`run_auction_mcmc` in `auction_mcmc.py` runs 8 diagonal-preconditioned MALA chains (`_mala_step`) in three stages:

1. Pilot and adaptation auction. All 8 chains start from dispersed axis-aligned and Gaussian points and run 10 equal-compute pilot steps. Each chain bids for extra adaptation steps based on acceptance deviation from 0.574, low movement, low spread, weak tail reach, and proximity to other chains. A fixed pool of 120 extra adaptation steps is distributed proportionally to bids on top of 6 base adaptation steps. Step sizes `h` and diagonal preconditioners `mass` are then strictly frozen before any kept particle is recorded.
2. Sampling auction with Horvitz-Thompson weighting. Using only the frozen burn-in diagnostics (nearest-chain isolation, mean radius, and adaptation rejection rate), the auction allocates unequal sampling counts $N_c$ summing to $8 \times 220 = 1760$ steps (bounded in $[165, \approx 286]$). Each chain runs $N_c$ frozen-kernel MALA steps, and each draw from chain $c$ receives `log_w = -np.log(N_c)`. Because $\sum_{t=1}^{N_c} 1/N_c = 1$ for every chain, the pooled weighted estimator has zero allocation bias.
3. Defensive mixture importance sampling for `log_z_hat`. `_importance_log_z` builds a 9-component diagonal multivariate Student-$t$ ($\nu = 5$) mixture from the 8 burn-in chain moments plus one pooled global component, draws 96 fresh i.i.d. probes, and evaluates `logsumexp(lp_prop - lq_prop) - log(96)`.

## Tricks

- Both `h` and `mass` are frozen before the first kept sampling step, keeping the production Markov chain strictly time-homogeneous.
- Top-bidding chains get a 1.20x step-size boost during the adaptation phase to help escape redundant basins before step sizes settle.
- Sampling allocations $N_c$ keep a 75% floor (`base_n = 165`) so Horvitz-Thompson weights stay well-conditioned while still shifting 25% of sampling compute to isolated or tail chains.
- `_importance_log_z` scales Student-$t$ components by $\sqrt{v \cdot (\nu - 2) / \nu}$ so proposal covariance matches the empirical variance rather than over-inflating in 8D and 10D.

## Guarantees

| | |
| :--- | :--- |
| In theory | Each frozen-kernel MALA chain satisfies exact Metropolis-Hastings detailed balance (`T2`). Because $N_c$ is decided strictly before sampling starts and each draw from chain $c$ has weight $1 / N_c$, every chain has equal expected total weight and zero allocation bias. `_importance_log_z` is unbiased for $Z$ on fresh draws. |
| Where it can break | Local MALA chains rarely jump between separated GMM modes, so finite-run mode weights still depend on how many chains land in each mode at initialization. The 96-draw IS `log_z_hat` has higher variance on 10D 6-mode mixtures when a mode is missed. |
| What the harness checks | At most 50,000 target calls per target, finite normalized weights, finite `log_z_hat`, no NaNs, cross-seed mean bias per $\sqrt{d} < 1.0$, SWD $< 5.0$, and wall time $\le 10$ s. |
| Measured | Held-in worst-mode/tail ESS per 1000 calls is 223.68 (SWD 0.564, bias 0.329). Held-out is 214.42 (SWD 0.660, bias 0.322). Wall time is 2.11 s (2112 calls per target). Single-seed `log_z_hat` errors are 0.27 (`gmm_4mode_8d`), 0.25 (`student_t_8d`), 0.04 (`student_t_10d`), and 2.67 (`gmm_6mode_10d`). |

## Good to know

- The sampler requires first-order gradients via `target.value_and_grad_batch` and zeroth-order `target.log_prob_batch` for the 96 IS evidence probes.
- Held-in targets are `gmm_4mode_8d` and `student_t_8d`; held-out targets are `gmm_6mode_10d` and `student_t_10d`, each averaged across 3 seeds.
- In `harness.py`, `_worst_mode_or_tail_ess_per_1k` computes Kish `is_ess` on the particle weights inside each mode or radius half, which does not discount MCMC autocorrelation; this metric is shared with the baseline.
- Earlier `results.tsv` rows from the version that adapted `h` during kept sampling are marked `discard`.

## Files

- `auction_mcmc.py`: two-stage auction preconditioned MALA, Horvitz-Thompson weighting, and defensive Student-$t$ IS `log_z_hat`.
- `harness.py`: multimodal and heavy-tailed targets, cross-seed bias gate, and scoring.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
