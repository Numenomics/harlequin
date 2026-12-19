# Harlequin ontology

Each prototype in [`Numenomics/harlequin`](README.md) is routed by two classification dimensions:

1. **Primary output representation** (six categories, selecting the verification harness template in `templates/`).
2. **Primary exactness tier** (`T0` through `T5`, selecting the gate helpers in `shared/gates.py`).

[`orchestrator_manifest.json`](orchestrator_manifest.json) assigns every project (`01` through `165`) to one primary `(representation, tier)` pair so catalog counts stay unambiguous. Some projects also expose a secondary route or guarantee (for example, [119 · CAP](projects/119_cap_block_proposals/README.md) pairs a normalized proposal with unbiased evidence estimation and conditional SIR chains, and [121 · TailFlow-SBI](projects/121_tailflow_sbi/README.md) pairs an implicit generator with split-conformal calibration).

For independent evaluation on real Stan models, salted Frontier geometries, and GPU workloads, see [`Numenomics/apin`](https://github.com/Numenomics/apin).

## 1. Six output representations (`templates/`)

| Representation | Template | Primary output | Core metrics & checks |
| :--- | :--- | :--- | :--- |
| `mcmc_stream` | `templates/harness_mcmc_stream.py` | Unweighted chains `(C, N, D)` or particle trajectories | Split-ESS (`min_ess`), `evals/ESS`, SWD, moment error, budget & wall cap |
| `weighted_particles` | `templates/harness_weighted_particles.py` | Particle cloud `(N, D)` + `log_weights` + `log_Z_hat` | `\|log_Z_hat - log_Z_true\|`, `is_ess`, `pareto_khat`, SWD, `mode_weight_tvd` |
| `tractable_density` | `templates/harness_tractable_density.py` | Normalized `q(theta)` with `sample()` and exact `log_q()` | ELBO / KL, IS-ESS, Pareto `k_hat`, SWD, normalization check |
| `implicit_generator` | `templates/harness_implicit_generator.py` | Samples `G(key, context)` without tractable `log_q` | SWD, Energy Distance, RBF MMD, held-out generalization, coverage |
| `functional` | `templates/harness_functional.py` | Expectations `E_p[f]`, moments, marginals, or operators | Functional error, stability bounds, held-in/held-out generalization |
| `certified_audit` | `templates/harness_certified_audit.py` | Certified enclosures `(lo, hi)` or diagnostic audit scores | Containment (`lo <= true <= hi`), ROC-AUC / calibration, zero false enclosures |

## 2. Six exactness tiers (`T0`–`T5` in `shared/gates.py`)

`shared/gates.py` exposes both boolean convenience gates (`gate_finite_unbiased`, `gate_certified_containment`, etc.) and structured `GateResult` helpers (`gate_t0_finite_unbiased` through `gate_t5_frequentist_coverage`). Evaluation budgets and wall-clock caps are enforced separately through `CountedTarget`, `MeteredTarget`, and `ExecToken`.

| Tier | Name | Gate helper | What the harness checks (and its limits) |
| :--- | :--- | :--- | :--- |
| `T0` | Finite-sample unbiased | `gate_finite_unbiased(estimates, true_val, tol_sigma=3.0)` | Replicate mean lies within `tol_sigma * SE` of `true_val`. Finite replicates can detect gross bias, not prove exact unbiasedness on their own. |
| `T1` | Certified containment | `gate_certified_containment(bounds_list, true_vals)` | Every finite interval `(lo, hi)` contains its reference value (`lo <= true <= hi`). |
| `T2` | Asymptotically exact | `gate_asymptotic_exact(swd, moment_err, max_swd=2.0, max_moment_err=2.0)` | Bounded Sliced Wasserstein Distance and moment error on synthetic targets. Asymptotic invariance comes from the mathematical transition or weighting argument, not from passing a finite SWD threshold alone. |
| `T3` | Tunable stability | `gate_tunable_stability(draws, max_abs=1e6)` | Non-empty finite draws bounded within `[-max_abs, max_abs]` for methods with an explicit bias-variance or step-size tradeoff. |
| `T4` | Structural projection | `gate_projection_generalization(held_in_score, held_out_score, min_held_out=-1e6)` | Finite held-in and held-out scores with held-out performance above `min_held_out`. |
| `T5` | Frequentist coverage | `gate_frequentist_coverage(coverages, lo=0.85, hi=0.98)` | Empirical interval or SBC coverage rates fall within `[lo, hi]`. |

## 3. Polishing fast approximations

Several prototypes upgrade a fast `T3` or `T4` approximation to a higher exactness tier when extra assumptions hold:

1. **Tractable density to weighted particles (`T4/T3 -> T2`)**: A normalized proposal `q(theta)` with exact `log_q` can be reweighted by `log_p(theta) - log_q(theta)` when `q` covers the support of `p` and the importance ratios have adequate tail behavior (diagnosed empirically with PSIS `k_hat` or backed by a defensive heavy-tailed component).
2. **Fitted proposal to Markov chain (`T4/T3 -> T2` or `T0`)**: A frozen pilot fit can warm-start, precondition, or serve as an independence / delayed-acceptance proposal inside a Metropolis-Hastings or conditional SIR kernel. Obtaining `T0` unbiased expectations requires an explicit valid coupling and uncensored meeting-time design.
3. **Empirical draws to audit (`T2 -> T1` or diagnostic check)**: Candidate draws and local derivative enclosures can feed deterministic interval verifiers or adversarial diagnostics that flag missed modes, stalled chains, or violated bounds.
