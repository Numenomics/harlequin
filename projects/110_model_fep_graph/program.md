# 110: FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes (Sheaf Model Selection)

You are researching **FEP-Style Cycle-Closure Perturbation Graphs** — inferring all $\binom{M}{2}$ pairwise log-Bayes factors across a family of $M$ candidate Bayesian models simultaneously via a sparse 2-edge-connected perturbation graph, conditional Student-$t$ dimension-lifting bridges, weighted Sheaf/Graph Laplacian reconciliation, and holonomy-driven mode-drop detection.

## Setup
- **Track**: Track T — Meta-Architecture & Portfolio Inference (Rollout: Wave 3)
- **Representation**: Weighted Particle Cloud (`harness_weighted_particles.py` | `T2` Asymptotically Exact)
- **Mutable file**: `model_fep_graph.py`
- **Immutable files**: `harness.py`, `shared/*`
- **Suites**:
  - Held-in: `nested_glm_16` (16 varying-dimension correlated-covariate GLM models, dims 2–6, 2 prior scales, exact analytical $\log Z$)
  - Held-out: `hierarchical_mixed_16` (16 mixed unimodal + bimodal hierarchical models, dims 3–6, exact analytical $\log Z$)

## Metric & Gates
- **Primary Metric** (higher is better): `-pairwise_rmse - 0.1 * max_pair_err - 0.02 * suite_wall_sec`
- **Hard Gate**:
  - Unbiased pairwise log-Bayes factors across all $\binom{16}{2} = 120$ pairs (`rmse <= 0.60`, `max_err <= 2.2`, `mean_bias <= 0.25`)
  - Synthetic mode-drop cycle-closure alarm recall `> 0.80` across 12 corrupted-edge trials
  - Strict `plan_key` / `exec_key` separation (zero adaptive-bias leakage)
  - Zero NaNs, total evals `<= 320,000` per suite, wall-clock time `<= 45.0s`
- **Baseline**: $M = 16$ independent Tempered SMC evidence runs (matched total evaluation budget).

## Research Directions
- **Exact Conditional Dimension Lifting**: Attach strictly normalized conditional Multivariate Student-$t_5$ pseudo-priors $q_{j \setminus i}(\theta_{j \setminus i} \mid \theta_S)$ fitted on `plan_key` pilot draws so $\int \tilde{P}_i^{(ij)} = Z_i$ identically by Fubini's theorem.
- **2-Edge-Connected Sparse Topology**: Build Kruskal MST on shared-parameter Bhattacharyya distance + lift penalty, then greedily add short cycle chords so every tree edge sits in $\ge 1$ cycle and high-value edges sit in overlapping cycles.
- **Adaptive 3-Tier Edge Router**: Route edges to Tier A (Direct IS / PSIS when $d_{j \setminus i}=0, \hat{k}<0.5$), Tier B (Meng–Wong BAR when overlap $I_{ij} \ge 0.05$), or Tier C (Replicated Tempered SMC bridge).
- **Weighted Graph Laplacian & Sherman–Morrison GLS Blame**: Solve $\hat{z}_{\text{rel}} = L^+ B^\top W_E \hat{\Delta}$ and localize silent mode-drops via leave-one-edge-out blame $t_e^{\text{blame}} = |r_e| / \sqrt{\hat{v}_e (1 - H_{ee})}$.
