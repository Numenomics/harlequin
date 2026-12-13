# 110 · FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes

Simultaneous Bayesian model selection across families of $M = 16$ nested and varying-dimension probabilistic models using a sparse 2-edge-connected perturbation graph, conditional Student-$t$ dimension-lifting bridges, weighted Graph Laplacian reconciliation, and zero-ground-truth cycle-closure holonomy diagnostics.

| | |
| :--- | :--- |
| Output | Pairwise log-Bayes factors & relative evidences (`weighted_particles`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.588 held-in / -0.212 held-out, baseline -0.675 / -0.355 |
| Score | $-\text{RMSE}_{\text{pair}} - 0.1\,\max|\text{err}| - 0.02\,\text{wall}$. Higher is better |

## The idea

Running $M$ independent marginal-likelihood estimators wastes budget re-integrating shared parameters from prior to posterior $M$ times and sums estimation variances across every pair. `model_fep_graph.py` borrows Free Energy Perturbation (FEP) perturbation graphs from computational chemistry:

1. **Conditional dimension lifting**: For any edge $(i \to j)$ with private parameters $\theta_{i \setminus j}$ and $\theta_{j \setminus i}$, lift both models onto $\Theta_{ij}$ using frozen, strictly normalized conditional Multivariate Student-$t_5$ pseudo-priors fitted from `plan_key` pilot draws. By Fubini's theorem, $\Delta_{ij} = \log(Z_j / Z_i)$ is 100% invariant to pseudo-prior approximation error.
2. **2-edge-connected graph**: Build a Kruskal MST on shared-parameter Bhattacharyya distance plus dimension-lift penalty, then add short cycle chords so every tree edge lies in $\ge 1$ cycle and overlapping cycles enable blame isolation.
3. **3-tier adaptive router**: Estimate each edge with the cheapest exact operator — Tier A Direct IS/PSIS ($\hat{k} < 0.5$), Tier B Meng–Wong Bridge Sampling (BAR, overlap $I_{ij} \ge 0.05$), or Tier C Replicated Tempered SMC bridge.
4. **Weighted Laplacian & holonomy refinement**: Solve $\hat{z}_{\text{rel}} = L^+ B^\top W_E \hat{\Delta}$ and compute fundamental cycle holonomies $h_C$ and Sherman–Morrison leave-one-edge-out blame scores $t_e^{\text{blame}} = |r_e| / \sqrt{\hat{v}_e (1 - H_{ee})}$. Escalate offending edges during `plan_key`, freeze the plan, and execute once on `exec_key`.

## Guarantees

| | |
| :--- | :--- |
| In theory | Strict `plan_key` / `exec_key` separation prevents adaptive-bias leakage; normalized conditional pseudo-priors preserve exact evidence ratios; GLS cycle-closure reconciliation achieves minimum-variance combination of edge estimators. |
| Where it can break | If both endpoints of an edge miss the same isolated mode in `exec_key` node sampling, that mode is invisible to local bridges unless a cycle connects through a model whose sampler found it. |
| What the harness checks | All $\binom{16}{2} = 120$ pairwise log-Bayes factors against exact analytical $\log Z$ (`rmse <= 0.60`, `max_err <= 2.2`, `mean_bias <= 0.25`), clean-graph alarm-free check + synthetic mode-drop cycle-closure alarm recall `> 0.80` on affected cycles across 12 corrupted-edge trials, budget $\le 320{,}000$ evals, wall time $\le 45$ s. |
| Measured | Held-in (`nested_glm_16`): RMSE 0.0642 (vs 0.4271 baseline, 6.7× lower), recall 1.00, 113,536 evals (vs 200,704). Held-out (`hierarchical_mixed_16`, Mahalanobis separation 5.7–6.0 on bimodal models): RMSE 0.0781 (vs 0.2427 baseline, 3.1× lower), recall 0.92, 115,200 evals. Wall time 30.73 s. |

## Files

- `model_fep_graph.py`: edge schema diff, conditional Student-$t$ pseudo-priors, 2-connected graph builder, 3-tier bridge router, weighted Laplacian MLE, and GLS holonomy diagnostics. Mutable.
- `harness.py`: 16-model GLM and mixed unimodal/bimodal suites with exact analytical $\log Z$, synthetic mode-drop recall audit, and score. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
