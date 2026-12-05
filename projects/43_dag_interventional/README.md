# 43 · Causal and DAG-aware interventional proposals

A DAG-aware MCMC sampler that estimates a sparse moral-graph precision matrix and causal descendant propagator from `target.adj` and metered gradient evaluations during warmup, then composes preconditioned HMC with causal `do`-interventional moves.

| | |
| :--- | :--- |
| Output | Correlated sample stream (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 308.43 held-in / 205.28 held-out, baseline 138.83 / 75.00 |
| Score | $\text{min\_ess\_per\_1k} - 0.5 \cdot \text{SWD}$, higher is better |

## The idea

In a directed acyclic graph with adjacency `target.adj`, the posterior Hessian is sparse on the moral graph (connecting each node to its parents, children, and co-parents). `run_dag_sampler` exploits only `target.adj` and metered oracle calls through `_MeteredDAGOracle`.

During a discarded warmup (`_fit_dag_geometry`), `_markov_blankets` extracts each node's Markov blanket from `target.adj`. The sampler collects $\max(\max_i |\text{MB}_i| + 4, 12)$ metered `log_prob_and_grad` evaluations around a short ascent path and solves a per-node ridge regression of gradient differences $-\Delta g_i$ on $\Delta x_{\text{MB}(i)}$ to estimate the sparse moral-graph precision $\hat{P}$. From $\hat{P}^{-1}$ it estimates structural parent-child slopes $\hat{W}_{i, \text{pa}(i)}$ on directed edges `adj[i, j] > 0` and forms the causal descendant propagation matrix $T = (I - \hat{W})^{-1}$.

Both $\hat{P}$ and $T$ are frozen before sampling. Each step of the four chains applies either:

1. `_preconditioned_hmc_step` (probability 0.95): 2-step leapfrog HMC with mass matrix $M = \hat{P}$ ($M^{-1} = \hat{P}^{-1}$) and `step_size = 0.78` jittered by $[0.85, 1.15]$, accepted with exact Metropolis-Hastings.
2. `_interventional_do_step` (probability 0.05): draws a random node $i$ and shift $\delta \sim \mathcal{N}(0, \sigma_i^2)$, proposes $x' = x + \delta T_{:, i}$ to propagate the intervention downstream through the DAG, and accepts with exact symmetric MH.

## Tricks

- Restricting each precision row to its moral-graph Markov blanket reduces the number of unknowns per node from $d$ to $|\text{MB}_i|$, so $\hat{P}$ is fitted from only 12 to 15 metered gradient evaluations.
- Two leapfrog steps at `step_size = 0.78` give total trajectory length $\approx 1.56 \approx \pi / 2$ in the whitened chart, near-orthogonalizing successive states in 2 gradient evaluations per sample.
- Caching `(lp, g)` across accepted and rejected steps avoids redundant oracle calls at the start of each HMC step.
- `_MeteredDAGOracle` in `harness.py` hides `weights_mat`, `sigma_node`, `obs_idx`, `y`, `sigma_y`, and `_post_*` from the sampler, and `harness.py` raises `ValueError` if `eval_count <= 0`.

## Guarantees

| | |
| :--- | :--- |
| In theory | $\hat{P}$ and $T$ are frozen before sampling. Both `_preconditioned_hmc_step` and `_interventional_do_step` satisfy exact detailed balance for any smooth target, including nonlinear or non-Gaussian DAGs. |
| Where it can break | On strongly nonlinear or multimodal DAGs, the local precision $\hat{P}$ and linear propagator $T$ fit around one pilot region will be approximate; exact MH preserves the stationary distribution, but ESS will drop compared to linear-Gaussian DAGs. |
| What the harness checks | No NaNs, chain shape $(4, 500, d)$, `eval_count > 0` and `eval_count <= 50,000` per target, `gate_asymptotic_exact` with SWD $\le 2.0$ and normalized mean error $\le 2.0$ against 2048 reference draws, wall time $\le 10$ s. |
| Measured | Held-in (`causal_dag_8d`): 308.44 min-ESS per 1000 evals, SWD 0.031. Held-out (`causal_dag_16d`): 205.30 min-ESS per 1000 evals, SWD 0.034. Wall time 1.18 s. |

## Good to know

- Both benchmark targets (`causal_dag_8d`, `causal_dag_16d`) are linear-Gaussian DAGs, where the moral-graph precision is exact and global.
- The earlier row in `results.tsv` that bypassed evaluation counting (`eval_count = 0`) by reading `weights_mat`, `sigma_node`, and `y` directly from `CausalDAGTarget` is marked `discard`.
- The sampler needs gradients (`log_prob_and_grad`) and the DAG adjacency matrix `adj`. It does not estimate $\log Z$.

## Files

- `dag_sampler.py`: moral-graph precision fitting, preconditioned HMC, and causal `do`-interventional moves (`run_dag_sampler`).
- `harness.py`: the `causal_dag_8d` and `causal_dag_16d` targets, `_MeteredDAGOracle`, gates, and score.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
