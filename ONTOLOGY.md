# `bayes-autoresearch` 6-Axis Ontology & Routing Architecture

> **Showroom Role:** This ontology is the conceptual paradigm catalog for [`Numenomics/harlequin`](README.md). Its ideas and output/exactness taxonomy feed [`Numenomics/apin`](https://github.com/Numenomics/apin) v3's `(Output, Access, Workload)` evaluation model, where promising paradigms graduate to real-posterior, Frontier, and GPU benchmarks.

The 108-project `bayes-autoresearch` catalog is organized around **6 Output Representations** (which determine the reusable evaluation harness template in `templates/`), **6 Exactness Tiers** (`T0`–`T5`, which determine the validity-gate module in `shared/gates.py`), and the **Polishability Bridge** connecting fast approximate inference to asymptotically exact or unbiased inference.

See [`orchestrator_manifest.json`](orchestrator_manifest.json) for the complete 108-project routing table.

---

## 1. Six Output Representations (`templates/`)

| Representation | Template | Primary Output | Core Metrics & Checks |
| :--- | :--- | :--- | :--- |
| **MCMC Stream** | `templates/harness_mcmc_stream.py` | Unweighted chains `(C, N, D)` or particle trajectories | Split-ESS (`min_ess`), `evals/ESS`, SWD, moment error, budget & wall cap |
| **Weighted Particles** | `templates/harness_weighted_particles.py` | Particle cloud `(N, D)` + `log_weights` + `log_Z_hat` | `|log_Z_hat - log_Z_true|`, `is_ess`, `pareto_khat`, SWD, `mode_weight_tvd` |
| **Tractable Density** | `templates/harness_tractable_density.py` | Normalized `q(theta)` with `sample()` and exact `log_q()` | ELBO / KL, IS-ESS, Pareto `k_hat`, SWD, exact normalization |
| **Implicit Generator** | `templates/harness_implicit_generator.py` | Samples `G(key, context)` without tractable `log_q` | SWD, Energy Distance, RBF MMD, held-out generalization, coverage |
| **Functional** | `templates/harness_functional.py` | Expectations `E_p[f]`, moments, marginals, or operators | Functional error, stability bounds, held-in/held-out generalization |
| **Certified Audit** | `templates/harness_certified_audit.py` | Certified enclosures `(lo, hi)` or diagnostic audit scores | Containment (`lo <= true <= hi`), ROC-AUC / calibration, zero false certs |

---

## 2. Six Exactness Tiers (`T0`–`T5` in `shared/gates.py`)

| Tier | Name | Gate Helper | Guarantee & Validation Rule |
| :--- | :--- | :--- | :--- |
| **T0** | **Finite-Sample Unbiased** | `gate_finite_unbiased(estimates, true_val, tol_sigma=3.0)` | Replicate estimates are statistically consistent with `true_val` (`|mean - true_val| <= tol_sigma * SE`). |
| **T1** | **Certified Containment** | `gate_certified_containment(bounds_list, true_vals)` | Every certified interval `(lo, hi)` strictly contains its ground-truth value (`lo <= true <= hi`), with finite bounds. |
| **T2** | **Asymptotically Exact** | `gate_asymptotic_exact(swd, moment_err, max_swd=2.0, max_moment_err=2.0)` | Sampler/estimator converges to the exact posterior; gated by bounded Sliced Wasserstein Distance and moment error. |
| **T3** | **Tunable / Bounded Stability** | `gate_tunable_stability(draws, max_abs=1e6)` | Tunable bias-variance or surrogate methods; gated by finite draws within `[-max_abs, max_abs]` and budget compliance. |
| **T4** | **Projection / Generalization** | `gate_projection_generalization(held_in_score, held_out_score, min_held_out=-1e6)` | Learned/variational projections; gated by finite held-in and held-out scores with held-out above `min_held_out`. |
| **T5** | **Frequentist Coverage** | `gate_frequentist_coverage(coverages, lo=0.85, hi=0.98)` | Calibrated posterior intervals / SBC; gated by empirical coverage rates falling within `[lo, hi]`. |

---

## 3. The Polishability Bridge

A central design principle of the catalog is the **Polishability Bridge**, which connects fast, approximate representations (`T3`/`T4`) to exact or unbiased representations (`T2`/`T0`):

1. **Tractable Density -> Weighted Particles (`T4/T3 -> T2`)**:
   Any `harness_tractable_density.py` solver that exposes exact normalized `log_q(theta)` can be immediately bridged into `harness_weighted_particles.py` via Importance Sampling (`log_w = log_p(theta) - log_q(theta)`), PSIS Pareto `k_hat` diagnostics, and post-hoc repair.
2. **Tractable / Implicit -> MCMC Stream (`T4/T3 -> T2/T0`)**:
   Learned proposals, radial collapses, or implicit generators can initialize or precondition `harness_mcmc_stream.py` chains (warm-start, mass-matrix adaptation, or delayed-acceptance MH proposals), converting approximation speed into exact asymptotic or coupled-unbiased draws.
3. **MCMC / Particles -> Certified Audit (`T2 -> T1`)**:
   Empirical draws and log-density evaluations feed into `harness_certified_audit.py` to detect mode collapse, duplicate/stalled chains, or enclosure violations.
