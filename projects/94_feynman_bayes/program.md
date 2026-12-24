# 94: Feynman Diagrammatic Perturbative Bayes (`feynman_bayes.py`)

You are researching **2-Loop / Higher-Order Feynman Diagrammatic Perturbative Bayes** — extending the 1-loop Gaussian Laplace approximation with 3rd- and 4th-order cumulant / vertex corrections (sunset, figure-eight, and tadpole diagrams) to accurately estimate `log_Z`, posterior `mean`, and posterior `var` on moderately non-Gaussian 4D–10D targets.

## Setup
- **Representation**: Functional (`harness_functional.py` / `T4`)
- **Mutable file**: `feynman_bayes.py` (`estimate_feynman_bayes`)
- **Immutable files**: `harness.py`, `shared/*`
- **Targets**:
  - Held-in: `quartic_4d`, `skew_cubic_6d`
  - Held-out: `quartic_8d`, `skew_quartic_10d`

## Metric & Gates
- **Primary Metric** (higher is better): `-mean(err_logz + err_mean + err_var)`
- **Hard Gate**:
  - Valid finite estimates, positive variance (`var > 0`), `wall <= 1.0s` per model
- **Baseline**: Standard 1-loop (Gaussian) Laplace approximation.

## Research Directions
- Compute 3rd- and 4th-order derivatives (cubic and quartic vertices) at MAP via finite differences or directional derivatives.
- Add 2-loop Feynman diagram corrections to `log_Z` (connected vacuum diagrams: figure-eight `~ V_4 G^2` and sunset `~ V_3^2 G^3`), 1-loop tadpole shift to `mean`, and 1-loop self-energy correction to `var`.
